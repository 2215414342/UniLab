#!/usr/bin/env python3
"""
Render the physics-step summary figure from per-backend benchmark JSONs.

Reads results.json produced by each benchmark/benchmark_physics_step_<backend>.py
script and produces one figure with three subplots (GO2 / G1 / Sharpa-Hand).
Each subplot shows env_steps/s vs batch size as a grouped bar chart, one
coloured bar per backend, drawn at fixed canonical positions so the same
backend always sits in the same slot within every group.

By default each backend is read from its canonical output path under
``benchmark/outputs/physics_step/<backend>/results.json``. Missing files are
silently treated as "backend not run yet" — their slot in every bar group
stays empty so plots from partial runs stay positionally comparable to fully
populated ones. CLI flags only override the path for individual backends.

Example:
    # Pick up every results.json from its default location
    uv run python benchmark/plot_physics_step_summary.py

    # Override a single backend
    uv run python benchmark/plot_physics_step_summary.py \\
        --isaacgym /alt/path/results.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    from benchmark.core import (
        BACKEND_ORDER,
        TICK_LENGTH_MAJOR,
        TICK_LINEWIDTH,
        apply_unilab_style,
        backend_color,
        backend_display,
        backend_hatch,
        ordered_backends,
        style_axes,
    )
except ModuleNotFoundError:
    from core import (
        BACKEND_ORDER,
        TICK_LENGTH_MAJOR,
        TICK_LINEWIDTH,
        apply_unilab_style,
        backend_color,
        backend_display,
        backend_hatch,
        ordered_backends,
        style_axes,
    )

# Font sizes are owned by this script (not plot_style) because the layout pad
# values below are tuned for this specific size stack. Change both together.
SUMMARY_FONT_SIZES: Dict[str, int] = {
    "font.size": 20,
    "axes.titlesize": 22,
    "axes.labelsize": 22,
    "xtick.labelsize": 20,
    "ytick.labelsize": 20,
    "legend.fontsize": 20,
    "figure.titlesize": 24,
}

# Three robots displayed in the summary figure. Display labels are stripped
# down to the robot family — these are pure physics-step benchmarks, the
# task variant (joystick/walk/flat/inhand) is irrelevant to the throughput
# story. GO1 was dropped from the summary because GO2 already covers the
# quadruped throughput story for this paper.
SUMMARY_TASKS: Tuple[str, ...] = (
    "go2_joystick_flat",
    "g1_walk_flat",
    "sharpa_inhand",
)
SUMMARY_TASK_DISPLAY: Dict[str, str] = {
    "go2_joystick_flat": "Go2",
    "g1_walk_flat": "G1",
    "sharpa_inhand": "Sharpa-Hand",
}

# Per-backend canonical results.json locations, matching each benchmark script's
# default --out-json. Summary script reads these directly; CLI flags only
# override individual paths when needed.
DEFAULT_RESULTS_PATHS: Dict[str, Path] = {
    "mj_step": Path("benchmark/outputs/physics_step/mj_step/results.json"),
    "motrixsim": Path("benchmark/outputs/physics_step/motrixsim/results.json"),
    "isaacsim": Path("benchmark/outputs/physics_step/isaacsim/results.json"),
    "isaacgym": Path("benchmark/outputs/physics_step/isaacgym/results.json"),
    "genesis": Path("benchmark/outputs/physics_step/genesis/results.json"),
    "mjwarp": Path("benchmark/outputs/physics_step/mjwarp/results.json"),
}


# --- Raw backend string -> canonical name. mj_step emits rollout_<N>t / numpy /
# mlx_native; all other scripts already emit the canonical key.
def _canonical_backend(raw: str, source_hint: str) -> str:
    if raw in BACKEND_ORDER:
        return raw
    if source_hint == "mj_step":
        if raw.startswith("rollout_") or raw in {"numpy", "mlx_native"}:
            return "unilab-mujoco"
    if source_hint == "mjwarp" and raw == "mujoco_warp":
        return "mjwarp"
    raise ValueError(
        f"Cannot map backend '{raw}' from source '{source_hint}' to a canonical name. "
        f"Known canonical backends: {list(BACKEND_ORDER)}."
    )


def _load_json_records(
    path: Path, source_hint: str
) -> List[Tuple[str, str, int, float]]:
    """Return list of (task, canonical_backend, batch_size, sps)."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    results = payload.get("results", [])
    out: List[Tuple[str, str, int, float]] = []
    for r in results:
        task = r["task"]
        backend = _canonical_backend(r["backend"], source_hint)
        out.append((task, backend, int(r["batch_size"]), float(r["sps"])))
    return out


def _collect(
    inputs: Dict[str, Optional[Path]],
) -> Tuple[Dict[Tuple[str, str, int], float], List[int], List[str]]:
    """Aggregate all JSON inputs into a (task, backend, batch) -> sps lookup."""
    sps: Dict[Tuple[str, str, int], float] = {}
    batch_set: set[int] = set()
    backends_present: set[str] = set()
    for source_hint, path in inputs.items():
        if path is None:
            continue
        for task, backend, batch, value in _load_json_records(path, source_hint):
            if task not in SUMMARY_TASKS:
                continue
            sps[(task, backend, batch)] = value
            batch_set.add(batch)
            backends_present.add(backend)
    batches = sorted(batch_set)
    return sps, batches, ordered_backends(backends_present)


def _plot_summary(
    sps: Dict[Tuple[str, str, int], float],
    batches: List[int],
    backends_present: List[str],
    out_path: Path,
    subplot_w_in: float,
    subplot_h_in: float,
    suptitle: Optional[str],
    y_scale: str,
) -> None:
    apply_unilab_style()
    matplotlib.rcParams.update(SUMMARY_FONT_SIZES)
    # Hatch styling: dark grey strokes (not pure black) at moderate weight so
    # the pattern reads cleanly without overpowering the fill colour.
    matplotlib.rcParams.update({"hatch.color": "#333333", "hatch.linewidth": 0.9})

    # All 6 canonical slots are always reserved, so missing-backend gaps stay
    # positionally identical across figures with different runtime coverage.
    bar_slots: List[str] = list(BACKEND_ORDER)
    n_slots = len(bar_slots)
    n_batches = len(batches)
    if n_batches == 0:
        raise ValueError("No batch sizes found in any provided JSON.")

    n_subplots = len(SUMMARY_TASKS)

    # Total figure size derives from subplot dimensions + fixed reservations.
    # Pad sizes track the 20-24pt font stack: one row of bold text ≈ 0.35in.
    left_pad_in = 1.2      # ylabel + ytick numbers (leftmost subplot only)
    right_pad_in = 0.3     # outer gutter
    suptitle_pad_in = 0.6 if suptitle else 0.0
    legend_pad_in = 0.6    # single-row legend just below suptitle
    subplot_title_pad_in = 0.6
    xlabel_pad_in = 1.1    # horizontal xtick + xlabel
    wspace_per_gap_in = 0.35

    fig_width = (
        left_pad_in
        + n_subplots * subplot_w_in
        + (n_subplots - 1) * wspace_per_gap_in
        + right_pad_in
    )
    fig_height = (
        suptitle_pad_in
        + legend_pad_in
        + subplot_title_pad_in
        + subplot_h_in
        + xlabel_pad_in
    )

    fig, axes = plt.subplots(
        1,
        n_subplots,
        figsize=(fig_width, fig_height),
        sharey=True,
    )
    if n_subplots == 1:
        axes = [axes]

    x = np.arange(n_batches, dtype=float)
    group_width = 0.84
    bar_width = group_width / n_slots
    offsets = (np.arange(n_slots) - (n_slots - 1) / 2.0) * bar_width

    for ax, task in zip(axes, SUMMARY_TASKS):
        for slot_idx, backend in enumerate(bar_slots):
            heights = [sps.get((task, backend, b), np.nan) for b in batches]
            mask = ~np.isnan(heights)
            xs = x[mask] + offsets[slot_idx]
            ys = np.asarray(heights)[mask]
            if xs.size == 0:
                continue
            ax.bar(
                xs,
                ys,
                width=bar_width,
                color=backend_color(backend),
                edgecolor="none",
                linewidth=0,
                hatch=backend_hatch(backend),
                label=backend_display(backend) if ax is axes[0] else None,
            )
        ax.set_title(SUMMARY_TASK_DISPLAY[task])
        ax.set_xticks(x)
        ax.set_xticklabels([str(b) for b in batches], rotation=0)
        ax.set_xlabel("Batch Size")
        if ax is axes[0]:
            ax.set_ylabel("Env Steps per Second")
        if y_scale == "log":
            ax.set_yscale("log")
            # Default minor ticks on log axes are tiny (~2pt) and barely
            # visible against thick spines. Bump them to ~60% of major tick
            # size with matching width so the 2,3,...,9 subdivisions read
            # clearly between decades.
            ax.tick_params(
                axis="y",
                which="minor",
                width=TICK_LINEWIDTH * 0.8,
                length=TICK_LENGTH_MAJOR * 0.6,
            )
        ax.margins(x=0.02)
        style_axes(ax)

    # Single-row legend just under the suptitle band.
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        order_index = {backend_display(b): i for i, b in enumerate(BACKEND_ORDER)}
        ordered = sorted(zip(labels, handles), key=lambda lh: order_index.get(lh[0], 999))
        labels_sorted = [lh[0] for lh in ordered]
        handles_sorted = [lh[1] for lh in ordered]
        legend_y_in = fig_height - suptitle_pad_in - legend_pad_in * 0.5
        legend_y = legend_y_in / fig_height
        fig.legend(
            handles_sorted,
            labels_sorted,
            loc="center",
            ncol=len(labels_sorted),
            bbox_to_anchor=(0.5, legend_y),
        )

    if suptitle:
        fig.suptitle(suptitle, y=1.0 - suptitle_pad_in * 0.5 / fig_height)

    # Manually budget vertical space for suptitle / legend / titles / xlabel
    # so the subplot drawing area lands inside the reserved zone; savefig
    # then trims any remaining outer whitespace via bbox_inches="tight".
    top_in = fig_height - suptitle_pad_in - legend_pad_in - subplot_title_pad_in
    bottom_in = xlabel_pad_in
    fig.subplots_adjust(
        left=left_pad_in / fig_width,
        right=1.0 - right_pad_in / fig_width,
        top=top_in / fig_height,
        bottom=bottom_in / fig_height,
        wspace=wspace_per_gap_in / subplot_w_in,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    print(f"Saved summary figure to {out_path} (figsize={fig_width:.2f}x{fig_height:.2f}in)")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render the physics-step summary figure from per-backend JSONs."
    )
    for hint, default_path in DEFAULT_RESULTS_PATHS.items():
        parser.add_argument(
            f"--{hint.replace('_', '-')}",
            type=Path,
            default=None,
            help=f"Override results.json path (default: {default_path}).",
        )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("benchmark/outputs/physics_step/summary.pdf"),
        help="Output figure path; format is selected by suffix (PDF or PNG).",
    )
    parser.add_argument(
        "--subplot-width",
        type=float,
        default=5.5,
        help="Drawing width of each subplot in inches; figure width is built up "
        "from this and the gutters/spacing. Default 5.5.",
    )
    parser.add_argument(
        "--subplot-height",
        type=float,
        default=3.4,
        help="Drawing height of each subplot in inches. Default 3.4.",
    )
    parser.add_argument(
        "--suptitle",
        type=str,
        default="Physics Step Throughput Across Backends",
        help="Figure-level title (set to empty string to omit).",
    )
    parser.add_argument(
        "--y-scale",
        choices=("linear", "log"),
        default="log",
        help="Y axis scale. log handles the large gap between CPU/GPU backends.",
    )
    args = parser.parse_args()

    overrides: Dict[str, Optional[Path]] = {
        "mj_step": args.mj_step,
        "motrixsim": args.motrixsim,
        "isaacsim": args.isaacsim,
        "isaacgym": args.isaacgym,
        "genesis": args.genesis,
        "mjwarp": args.mjwarp,
    }
    inputs: Dict[str, Optional[Path]] = {}
    for hint, default_path in DEFAULT_RESULTS_PATHS.items():
        chosen = overrides[hint] if overrides[hint] is not None else default_path
        if chosen.is_file():
            inputs[hint] = chosen
            print(f"[{hint}] using {chosen}")
        else:
            inputs[hint] = None
            print(f"[{hint}] no results.json at {chosen} — slot will be empty")

    sps, batches, backends_present = _collect(inputs)
    if not backends_present:
        raise SystemExit(
            f"No data for the canonical backends {list(BACKEND_ORDER)} found in the provided JSONs."
        )

    _plot_summary(
        sps=sps,
        batches=batches,
        backends_present=backends_present,
        out_path=args.out,
        subplot_w_in=args.subplot_width,
        subplot_h_in=args.subplot_height,
        suptitle=args.suptitle or None,
        y_scale=args.y_scale,
    )


if __name__ == "__main__":
    main()
