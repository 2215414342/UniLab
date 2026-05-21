#!/usr/bin/env python3
"""Render a training-efficiency comparison figure (reward vs wall time).

Reads JSON files produced by benchmark/parse_wandb_runs.py — one JSON per
training method, each containing 1+ seed runs with raw ``time_seconds`` and
``reward_raw`` arrays.

Per-method normalisation: every seed of one method is divided by the *shared*
peak ``max(reward_raw)`` across that method's seeds, so the fastest seed lands
at 1.0 and slower seeds sit below — inter-seed variance survives. Multi-seed
aggregation interpolates each run onto a uniform time grid (default step = 5s),
then plots the seed mean as the main line and the seed min/max as a
translucent envelope band.

Each method's curve is drawn only up to the end of its shortest seed, so the
band never extrapolates beyond data.

Example::

    uv run python benchmark/plot_training_efficiency.py \\
        --series \\
            unilab-fastsac=benchmark/outputs/training_efficiency/unilab_fastsac.json \\
            holosoma=benchmark/outputs/training_efficiency/holosoma.json \\
        --out benchmark/outputs/training_efficiency/figA_unilab_vs_holosoma.png \\
        --title "G1 Walk: UniLab (FastSAC) vs Holosoma"
"""

from __future__ import annotations

import argparse
import colorsys
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle


class _MultiColorSwatch:
    """Carries a list of colours so a custom handler can render them as
    stacked rectangles inside a single legend slot. ``orientation`` is
    ``"vertical"`` (rows, top-to-bottom) or ``"horizontal"`` (columns,
    left-to-right)."""

    def __init__(self, colors: List[str], orientation: str = "vertical") -> None:
        self.colors = colors
        self.orientation = orientation


class _MultiColorSwatchHandler:
    """matplotlib legend handler that paints _MultiColorSwatch's colours as
    equal-sized adjacent rectangles, so one legend entry can demonstrate
    multiple algorithm hues sharing the same task tint."""

    def legend_artist(self, legend, orig_handle, fontsize, handlebox):
        x0, y0 = handlebox.xdescent, handlebox.ydescent
        w, h = handlebox.width, handlebox.height
        n = len(orig_handle.colors)
        patches = []
        if orig_handle.orientation == "horizontal":
            seg_w = w / n
            for i, color in enumerate(orig_handle.colors):
                rect = Rectangle(
                    (x0 + i * seg_w, y0),
                    seg_w,
                    h,
                    facecolor=color,
                    edgecolor="none",
                    transform=handlebox.get_transform(),
                )
                handlebox.add_artist(rect)
                patches.append(rect)
        else:  # vertical: top-to-bottom rows
            seg_h = h / n
            for i, color in enumerate(orig_handle.colors):
                # Row 0 is the top row, so subtract from y0+h.
                rect = Rectangle(
                    (x0, y0 + h - (i + 1) * seg_h),
                    w,
                    seg_h,
                    facecolor=color,
                    edgecolor="none",
                    transform=handlebox.get_transform(),
                )
                handlebox.add_artist(rect)
                patches.append(rect)
        return patches[0]

try:
    from benchmark.core import (
        apply_unilab_style,
        style_axes,
        training_method_color,
        training_method_display,
    )
except ModuleNotFoundError:
    from core import (
        apply_unilab_style,
        style_axes,
        training_method_color,
        training_method_display,
    )

# Task-level metadata. Colour is owned by `method` (see
# TRAINING_METHOD_COLORS); within a panel, multiple tasks of the same method
# share that colour and are distinguished by line style. Display names are
# rendered in the task legend group.
# Each training-method slug splits into a family (row prefix in the method
# legend) and an environment (short label inside that row). Holosoma trains
# fastsac on a different framework so it lives in the fastsac row; the
# upstream FlashSAC repo is grouped under flashsac with the env "Flashsac
# (original)".
METHOD_FAMILY: Dict[str, str] = {
    "unilab-fastsac": "Fastsac",
    "holosoma": "Fastsac",
    "unilab-flashsac": "Flashsac",
    "flashsac-original": "Flashsac",
    "mjlab-ppo": "PPO",
}
METHOD_ENV: Dict[str, str] = {
    "unilab-fastsac": "UniLab",
    "holosoma": "Holosoma",
    "unilab-flashsac": "UniLab",
    "flashsac-original": "Flashsac(original)",
    "mjlab-ppo": "MJLab",
}


TASK_DISPLAY: Dict[str, str] = {
    "box-lift": "Box Lifting",
    "crawl-slope": "Crawl Slope",
}
# All curves stay solid — task is encoded by a per-task tint applied to the
# method's base colour (HLS-space lightness shift, optionally desaturating).
# Box Lift uses the canonical colour; Crawl Slope shifts toward a lighter,
# less-saturated variant so the two are independently readable while still
# sharing the same hue family.
# Each entry: (lightness_delta, saturation_scale). delta in [-1, 1],
# scale multiplies current saturation.
TASK_TINT: Dict[str, Tuple[float, float]] = {
    "box-lift": (0.0, 1.0),       # method colour, unchanged
    "crawl-slope": (0.18, 0.65),  # lighter + less saturated
}


def _tint_color(hex_color: str, light_delta: float, sat_scale: float) -> str:
    """Return ``hex_color`` shifted in HLS space.

    ``light_delta`` adds to lightness (clamped to [0, 1]); ``sat_scale``
    multiplies saturation (clamped). Used to derive per-task variants from
    each method's canonical colour without losing the hue identity.
    """
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4))
    hue, lit, sat = colorsys.rgb_to_hls(r, g, b)
    lit = max(0.0, min(1.0, lit + light_delta))
    sat = max(0.0, min(1.0, sat * sat_scale))
    r2, g2, b2 = colorsys.hls_to_rgb(hue, lit, sat)
    return "#{:02X}{:02X}{:02X}".format(
        int(round(r2 * 255)), int(round(g2 * 255)), int(round(b2 * 255))
    )


# Local font-size dict — owned by this script so layout pad stays in sync.
# Sized for a paper single-column figure (~3.3" wide each panel), where the
# previous 18-22pt stack consumed too much real estate. Legend is one tier
# smaller than body text so 4 methods stay on a single row.
PLOT_FONT_SIZES: Dict[str, int] = {
    "font.size": 12,
    "axes.titlesize": 11,
    "axes.labelsize": 13,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 11,
    "figure.titlesize": 15,
}


def _parse_series(items: List[str]) -> List[Tuple[str, Optional[str], Path]]:
    """Parse ``method[:task]=path`` strings; preserves CLI order.

    ``method=path``           → (method, None, path)
    ``method:task=path``      → (method, task, path)

    Task is optional. When present it drives line style (and a second legend
    group); when absent the series renders as a solid line with no task
    legend entry.
    """
    parsed: List[Tuple[str, Optional[str], Path]] = []
    for item in items:
        if "=" not in item:
            raise argparse.ArgumentTypeError(
                f"--series entry '{item}' missing '=': expected method[:task]=path/to.json"
            )
        lhs, raw_path = item.split("=", 1)
        lhs = lhs.strip()
        path = Path(raw_path.strip())
        if not lhs or not raw_path.strip():
            raise argparse.ArgumentTypeError(f"--series entry '{item}' has empty method or path.")
        if ":" in lhs:
            method, task = lhs.split(":", 1)
            method = method.strip()
            task = task.strip() or None
        else:
            method, task = lhs, None
        if not method:
            raise argparse.ArgumentTypeError(f"--series entry '{item}' has empty method.")
        if not path.is_file():
            raise argparse.ArgumentTypeError(f"--series entry '{item}': path does not exist: {path}")
        parsed.append((method, task, path))
    return parsed


def _load_method_runs(path: Path) -> List[Dict[str, List[float]]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    runs = payload.get("runs", [])
    if not runs:
        raise ValueError(f"{path}: 'runs' is empty.")
    return runs


def _method_minmax(runs: List[Dict[str, List[float]]]) -> Tuple[float, float]:
    """Min and max reward across all seeds of one method — shared normaliser.

    Per-method (not per-seed) so inter-seed variance survives normalisation;
    the seed that reaches the highest peak lands at 1.0, the seed at the
    lowest start lands at 0.0, and other seeds sit between.
    """
    lo = np.inf
    hi = -np.inf
    for run in runs:
        r = np.asarray(run["reward_raw"], dtype=np.float64)
        if r.size:
            lo = min(lo, float(np.nanmin(r)))
            hi = max(hi, float(np.nanmax(r)))
    if not (np.isfinite(lo) and np.isfinite(hi)) or hi <= lo:
        # Degenerate range; fall back to [0, max(|hi|, 1)] so division is safe.
        return 0.0, max(abs(hi) if np.isfinite(hi) else 1.0, 1.0)
    return lo, hi


def _aggregate_method(
    runs: List[Dict[str, List[float]]],
    time_step_sec: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Return (grid_time, mean, lo, hi, common_end_sec) for one method.

    Each run is normalised independently, then interpolated onto a uniform
    grid stepping by ``time_step_sec`` from 0 up to the shortest seed's end.
    ``lo``/``hi`` are the per-grid-point min/max across seeds (true envelope,
    not a Gaussian half-radius).
    """
    lo, hi = _method_minmax(runs)
    scale = hi - lo
    norm_pairs: List[Tuple[np.ndarray, np.ndarray]] = []
    end_times: List[float] = []
    for run in runs:
        t = np.asarray(run["time_seconds"], dtype=np.float64)
        r = np.asarray(run["reward_raw"], dtype=np.float64)
        if t.size != r.size or t.size == 0:
            raise ValueError(
                f"Run '{run.get('run_id', '?')}' has mismatched/empty arrays "
                f"({t.size} time, {r.size} reward)."
            )
        # Min-max normalisation: each method maps to [0, 1] using its own
        # (min, max) across seeds. This keeps every panel in the same y range
        # even when early-training reward is negative (e.g. FlashSAC original
        # starts around -3 on G1 walk).
        norm_pairs.append((t, (r - lo) / scale))
        end_times.append(float(t[-1]))

    common_end = min(end_times)
    if common_end <= 0:
        raise ValueError("All seeds have zero training duration.")

    n_steps = max(int(np.floor(common_end / time_step_sec)) + 1, 2)
    grid = np.linspace(0.0, common_end, n_steps)

    interp = np.empty((len(norm_pairs), grid.size), dtype=np.float64)
    for i, (t, r) in enumerate(norm_pairs):
        interp[i] = np.interp(grid, t, r, left=r[0], right=r[-1])

    mean = interp.mean(axis=0)
    lo = interp.min(axis=0)
    hi = interp.max(axis=0)
    return grid, mean, lo, hi, common_end


def _draw_panel(
    ax,
    title: str,
    series: List[Tuple[str, Optional[str], Path]],
    time_step_sec: float,
) -> List[Tuple[str, Optional[str], str, float]]:
    """Render one comparison panel. Returns (method, task, color, common_end_sec) per series."""
    legend_entries: List[Tuple[str, Optional[str], str, float]] = []
    # Track end-point xy of every label placed so we can flip a new label to
    # "below the endpoint" when it would otherwise stack on top of an
    # existing one — important when two methods terminate close together
    # near the top of the panel (panel (a) FastSAC vs FlashSAC UniLab).
    placed_label_pts: List[Tuple[float, float]] = []
    for method, task, path in series:
        runs = _load_method_runs(path)
        grid_sec, mean, lo, hi, common_end = _aggregate_method(runs, time_step_sec)
        grid_min = grid_sec / 60.0
        base_color = training_method_color(method)
        if task and task in TASK_TINT:
            light_delta, sat_scale = TASK_TINT[task]
            curve_color = _tint_color(base_color, light_delta, sat_scale)
        else:
            curve_color = base_color
        label = training_method_display(method)

        ax.plot(grid_min, mean, color=curve_color, linewidth=1.5, label=label)
        if mean.size > 1 and np.any(hi > lo):
            # Slightly lower alpha than the single-task default (0.25 → 0.18)
            # so two same-method bands of different tasks don't muddy each
            # other where they overlap.
            band_alpha = 0.18 if task else 0.25
            ax.fill_between(grid_min, lo, hi, color=curve_color, alpha=band_alpha, linewidth=0)

        # End-of-curve marker: small dot + "X.X min" text in the curve's
        # colour. Default placement is above-and-to-the-right of the endpoint.
        # If a previously-placed label is close (overlapping risk near the
        # top of the panel), flip this one to below-and-to-the-right.
        end_x = float(grid_min[-1])
        end_y = float(mean[-1])
        ax.plot([end_x], [end_y], marker="o", color=curve_color, markersize=5, linestyle="none")
        # Heuristic collision check: if a previously-placed label sits
        # within ~15% of the panel's longest-curve x extent on the x axis
        # AND within 0.15 on the y axis, flip the new one below. We don't
        # know the panel's final xlim yet (set after the loop), so use the
        # currently-known longest endpoint as the proxy.
        seen_x_max = max([end_x] + [px for px, _ in placed_label_pts])
        x_threshold = max(seen_x_max * 0.15, 1.0)
        flip_below = any(
            abs(end_x - px) < x_threshold and abs(end_y - py) < 0.15
            for px, py in placed_label_pts
        )
        ax.annotate(
            f"{end_x:.1f} min",
            xy=(end_x, end_y),
            xytext=(6, -4) if flip_below else (6, 4),
            textcoords="offset points",
            color=curve_color,
            fontsize=matplotlib.rcParams["axes.labelsize"] * 0.85,
            ha="left",
            va="top" if flip_below else "bottom",
        )
        placed_label_pts.append((end_x, end_y))

        legend_entries.append((method, task, curve_color, common_end))
        task_tag = f" [{task}]" if task else ""
        print(
            f"[{title}] {method}{task_tag}: {len(runs)} seed(s), "
            f"common end {common_end / 60:.2f} min, "
            f"final mean {mean[-1]:.3f} (min {lo[-1]:.3f}, max {hi[-1]:.3f})"
        )

    ax.set_xlabel("Training Time (minutes)")
    # Lift the title away from the axes top so end-of-curve "X.X min"
    # labels on near-1.0 reward curves don't run into it.
    ax.set_title(title, pad=12)
    # Min-max normalisation keeps every curve in [0, 1] regardless of raw
    # reward sign, so lock the y axis to that range. Small headroom on top
    # so endpoints at 1.0 + their "X.X min" label sit clear of the spine.
    ax.set_ylim(0.0, 1.05)
    # Right margin: leave headroom so end-of-curve "X.X min" labels (drawn
    # to the upper-right of the endpoint, ~60pt wide at axes.labelsize*0.85)
    # never clip past the panel edge. 1.30 covers labels up to "XXX.X min"
    # even on narrow (~3" wide) panels where each minute is only a few pt.
    max_end_min = max(e[3] / 60.0 for e in legend_entries)
    ax.set_xlim(left=0, right=max_end_min * 1.30)
    style_axes(ax)
    # Override style_axes' default spine/tick widths — the shared values
    # (1.6 / 1.4) are tuned for the 18-22pt physics-step stack and look
    # heavy at this script's 12pt single-column sizing.
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(0.9)
    ax.tick_params(axis="both", which="major", width=0.8, length=3.5)
    return legend_entries


def _plot_panels(
    panels: List[Tuple[str, List[Tuple[str, Optional[str], Path]]]],
    out_path: Path,
    suptitle: str,
    time_step_sec: float,
    panel_width: float,
    panel_height: float,
) -> None:
    apply_unilab_style()
    matplotlib.rcParams.update(PLOT_FONT_SIZES)

    n_panels = len(panels)
    # Fixed pads (inches), tuned to PLOT_FONT_SIZES (12pt body / 11pt ticks).
    # Roughly 60% of the previous values, which were sized for 18-22pt text.
    left_pad = 0.7    # ylabel + ytick numbers (leftmost only)
    right_pad = 0.15  # outer gutter
    suptitle_pad = 0.3 if suptitle else 0.0
    # Legend layout: two hand-drawn blocks, one above each panel.
    #   - Method block (panel-a side): rows = method families, each row
    #     lists "family: env env" with one colour swatch per env.
    #   - Task   block (panel-b side): rows = tasks, each row lists
    #     "task: env env" with one tinted swatch per env (env hue follows
    #     the method colour, task tint follows TASK_TINT).
    # Both blocks share the same row count (= number of method families,
    # since the task block reuses the method colours per env).
    method_families: List[str] = []  # ordered, unique
    family_envs: Dict[str, List[Tuple[str, str]]] = {}  # family -> [(env, method_slug)]
    for _, series in panels:
        for method, _, _ in series:
            fam = METHOD_FAMILY.get(method, method)
            env = METHOD_ENV.get(method, method)
            if fam not in method_families:
                method_families.append(fam)
                family_envs[fam] = []
            if all(m != method for _, m in family_envs[fam]):
                family_envs[fam].append((env, method))
    method_nrows = len(method_families)
    unique_tasks = []
    for _, series in panels:
        for _, task, _ in series:
            if task and task not in unique_tasks:
                unique_tasks.append(task)
    task_nrows = len(unique_tasks)
    legend_nrows = max(method_nrows, task_nrows, 1)
    legend_row_in = 0.30
    legend_pad = legend_row_in * legend_nrows + 0.05
    # Headroom for subplot titles: title text + title pad (12pt ≈ 0.17")
    # + a small buffer so end-of-curve "X.X min" labels on near-1.0
    # reward curves don't run into the title.
    subplot_title_pad = 0.25
    xlabel_pad = 0.55
    wspace_in = 0.35  # inter-subplot gap

    fig_w = left_pad + n_panels * panel_width + (n_panels - 1) * wspace_in + right_pad
    fig_h = suptitle_pad + legend_pad + subplot_title_pad + panel_height + xlabel_pad

    fig, axes = plt.subplots(1, n_panels, figsize=(fig_w, fig_h), sharey=True)
    if n_panels == 1:
        axes = [axes]

    # Draw every panel; track which (method, task) pairs were actually
    # rendered so the task block only lists tasks that appear in the data.
    rendered_tasks: List[str] = []
    for ax, (title, series) in zip(axes, panels):
        legend_entries = _draw_panel(ax, title, series, time_step_sec)
        for _, task, _, _ in legend_entries:
            if task and task not in rendered_tasks:
                rendered_tasks.append(task)

    # Leftmost subplot owns the ylabel.
    axes[0].set_ylabel("Mean Reward")

    # Lock the subplot positions BEFORE drawing the legends — the method /
    # task blocks centre themselves above each panel using ax.get_position(),
    # so the panels' final geometry must already be in place.
    top_in = fig_h - suptitle_pad - legend_pad - subplot_title_pad
    bottom_in = xlabel_pad
    fig.subplots_adjust(
        left=left_pad / fig_w,
        right=1.0 - right_pad / fig_w,
        top=top_in / fig_h,
        bottom=bottom_in / fig_h,
        wspace=wspace_in / panel_width,
    )

    # Both legend blocks live inside the band between suptitle and panel
    # titles. Rows are evenly spaced across that band; each block has its
    # own horizontal centre (above its panel).
    band_top = 1.0 - (suptitle_pad + 0.05) / fig_h
    row_h_frac = legend_row_in / fig_h
    # y of the first row (label baseline); subsequent rows step down by
    # row_h_frac. Centred on the band, not the band top.
    band_first_row_y = band_top - row_h_frac * 0.5
    row_ys = [band_first_row_y - row_h_frac * i for i in range(legend_nrows)]

    # Per-row geometry shared by both blocks (figure-fraction units).
    fontsize_pt = PLOT_FONT_SIZES["legend.fontsize"]
    swatch_w_in = 0.30
    swatch_h_in = 0.14
    swatch_w = swatch_w_in / fig_w
    swatch_h = swatch_h_in / fig_h
    text_gap_in = fontsize_pt * 0.4 / 72.0
    text_gap = text_gap_in / fig_w
    prefix_gap_in = fontsize_pt * 0.6 / 72.0
    prefix_gap = prefix_gap_in / fig_w
    env_gap_in = fontsize_pt * 0.9 / 72.0
    env_gap = env_gap_in / fig_w

    # Helper: measure a string's width in figure-fraction.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bbox_inv = fig.transFigure.inverted()
    _measure_text = fig.text(0, 0, "", fontsize=fontsize_pt)

    def _text_w(s: str) -> float:
        _measure_text.set_text(s)
        tb = _measure_text.get_window_extent(renderer).transformed(bbox_inv)
        return tb.width

    def _row_width(prefix: str, items: List[Tuple[str, object]]) -> float:
        """Width of one row: 'prefix: <sw env> <sw env> ...'.
        ``items`` is a list of (env_label, swatch_payload) — payload is
        passed through to the swatch drawer; we only need the env_label
        here for width measurement.
        """
        w = _text_w(prefix + ":") + prefix_gap
        for i, (env_label, _) in enumerate(items):
            if i > 0:
                w += env_gap
            w += swatch_w + text_gap + _text_w(env_label)
        return w

    # ----- Build per-row content for the method block -----
    # Each row: (prefix, [(env_label, base_color), ...])
    method_rows: List[Tuple[str, List[Tuple[str, str]]]] = []
    for fam in method_families:
        items = [
            (env, training_method_color(method))
            for (env, method) in family_envs[fam]
        ]
        method_rows.append((fam, items))

    # ----- Build per-row content for the task block -----
    # Every task row shows the same env columns — the union of envs that
    # appear with *any* task across the panels — so missing data reads as
    # "swatch placeholder, no curve yet" rather than "this env doesn't
    # participate". Env order is the union order across method families
    # (Fastsac first, then Flashsac, etc.) so task columns align visually
    # with their method-block counterparts.
    task_envs: List[Tuple[str, str]] = []  # [(env, representative_method_slug)]
    for fam in method_families:
        for env, method in family_envs[fam]:
            if all(env != e for e, _ in task_envs):
                # Only include envs that appear with at least one task
                # somewhere in the panels — pure no-task methods (e.g.
                # panel-a series without a task slug) shouldn't pollute
                # the task block.
                appears_with_task = any(
                    METHOD_ENV.get(m) == env and t
                    for _, ser in panels
                    for m, t, _ in ser
                )
                if appears_with_task:
                    task_envs.append((env, method))
    task_rows: List[Tuple[str, List[Tuple[str, str]]]] = []
    for task in rendered_tasks:
        light_delta, sat_scale = TASK_TINT.get(task, (0.0, 1.0))
        items = [
            (env, _tint_color(training_method_color(method), light_delta, sat_scale))
            for env, method in task_envs
        ]
        task_rows.append((TASK_DISPLAY.get(task, task), items))

    # Block widths: max row width across each block's rows. We line the
    # rows up by right-aligning their prefixes (so colons sit on a column),
    # then content flows left-to-right after the prefix.
    method_prefix_w = max(_text_w(p + ":") for p, _ in method_rows) if method_rows else 0
    task_prefix_w = max(_text_w(p + ":") for p, _ in task_rows) if task_rows else 0
    method_content_w = max(
        (
            _row_width(p, items) - (_text_w(p + ":"))
            for p, items in method_rows
        ),
        default=0,
    )
    task_content_w = max(
        (
            _row_width(p, items) - (_text_w(p + ":"))
            for p, items in task_rows
        ),
        default=0,
    )
    method_block_w = method_prefix_w + method_content_w
    task_block_w = task_prefix_w + task_content_w

    # Horizontal centres for each block: above each panel. Use the
    # subplot's current axes position to find each panel's centre.
    panel_centers_x: List[float] = []
    for ax in axes:
        pos = ax.get_position()
        panel_centers_x.append((pos.x0 + pos.x1) / 2)

    def _draw_block(
        block_x_centre: float,
        rows: List[Tuple[str, List[Tuple[str, str]]]],
        prefix_w: float,
        block_w: float,
    ) -> None:
        block_left = block_x_centre - block_w / 2
        prefix_right = block_left + prefix_w
        content_left = block_left + prefix_w
        for row_idx, (prefix, items) in enumerate(rows):
            y = row_ys[row_idx]
            # Right-align the prefix so the colons line up vertically.
            fig.text(
                prefix_right,
                y,
                prefix + ":",
                ha="right",
                va="center",
                fontsize=fontsize_pt,
            )
            x = content_left + prefix_gap
            for i, (env_label, color) in enumerate(items):
                if i > 0:
                    x += env_gap
                # Swatch centred vertically on the label baseline.
                rect = Rectangle(
                    (x, y - swatch_h / 2),
                    swatch_w,
                    swatch_h,
                    facecolor=color,
                    edgecolor="none",
                    transform=fig.transFigure,
                    clip_on=False,
                )
                fig.add_artist(rect)
                x += swatch_w + text_gap
                fig.text(
                    x,
                    y,
                    env_label,
                    ha="left",
                    va="center",
                    fontsize=fontsize_pt,
                )
                x += _text_w(env_label)

    # Method block above panel 0, task block above panel 1 (or panel 0 if
    # only one panel exists).
    _draw_block(panel_centers_x[0], method_rows, method_prefix_w, method_block_w)
    if task_rows:
        task_panel_idx = 1 if len(panel_centers_x) > 1 else 0
        _draw_block(panel_centers_x[task_panel_idx], task_rows, task_prefix_w, task_block_w)

    _measure_text.remove()

    if suptitle:
        fig.suptitle(suptitle, y=1.0 - suptitle_pad * 0.5 / fig_h)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved {out_path} (figsize={fig_w:.2f}x{fig_h:.2f}in, {n_panels} panel(s))")


def _parse_panel(panel_args: List[str]) -> Tuple[str, List[Tuple[str, Optional[str], Path]]]:
    """Parse one --panel block: first element = title, rest = method[:task]=path entries."""
    if len(panel_args) < 2:
        raise argparse.ArgumentTypeError(
            "--panel needs a title followed by at least one method[:task]=path entry."
        )
    title = panel_args[0]
    series = _parse_series(panel_args[1:])
    return title, series


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Render training-efficiency comparison from parse_wandb_runs.py JSONs. "
            "Supply one or more --panel blocks; each becomes one subplot in a single 1xN figure."
        )
    )
    parser.add_argument(
        "--panel",
        action="append",
        nargs="+",
        metavar="TITLE_OR_SERIES",
        required=True,
        help=(
            "One subplot: first value is its title, remaining values are method=path "
            "entries. Repeat --panel for multi-subplot figures, e.g. "
            "--panel '(a) FastSAC' unilab-fastsac=...json holosoma=...json "
            "--panel '(b) FlashSAC' unilab-flashsac=...json flashsac-original=...json"
        ),
    )
    parser.add_argument(
        "--suptitle",
        type=str,
        default="",
        help="Optional figure-level title shown above the legend.",
    )
    parser.add_argument("--out", type=Path, required=True, help="Output figure path.")
    parser.add_argument(
        "--time-step-sec",
        type=float,
        default=5.0,
        help="Time grid step in seconds (default 5).",
    )
    parser.add_argument(
        "--panel-width",
        type=float,
        default=3.35,
        help="Drawing width of each subplot in inches (default 3.35). Paired "
        "with --panel-height default these produce a ~2.3:1 figure aspect.",
    )
    parser.add_argument(
        "--panel-height",
        type=float,
        default=1.8,
        help="Drawing height of each subplot in inches (default 1.8).",
    )
    args = parser.parse_args()

    panels = [_parse_panel(p) for p in args.panel]

    _plot_panels(
        panels=panels,
        out_path=args.out,
        suptitle=args.suptitle,
        time_step_sec=args.time_step_sec,
        panel_width=args.panel_width,
        panel_height=args.panel_height,
    )


if __name__ == "__main__":
    main()
