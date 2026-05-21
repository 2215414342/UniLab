#!/usr/bin/env python3
"""Plot per-platform training curves from algorithm+task JSON exports.

Each input JSON is expected to describe one algorithm+task group and contain
one or more platform/device variants in ``runs``. The script renders one
figure per JSON so each task panel compares platform/device training curves.

Example::

    uv run python benchmark/plot_training_platform_curves.py \\
        --input-dir benchmark/outputs/training_efficiency/wandb_by_algo_task \\
        --out-dir benchmark/outputs/training_efficiency/platform_curves

    # Match training-efficiency's per-figure min/max reward normalisation.
    uv run python benchmark/plot_training_platform_curves.py --normalize-reward
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

try:
    from benchmark.core import (
        apply_unilab_style,
        platform_device_color,
        platform_device_display,
        style_axes,
    )
except ModuleNotFoundError:
    from core import (
        apply_unilab_style,
        platform_device_color,
        platform_device_display,
        style_axes,
    )


PLOT_FONT_SIZES: Dict[str, int] = {
    "font.size": 12,
    "axes.titlesize": 12,
    "axes.labelsize": 13,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 10,
    "figure.titlesize": 14,
}

METHOD_DISPLAY: Dict[str, str] = {
    "fastsac": "FastSAC",
    "flashsac": "FlashSAC",
    "ppo": "PPO",
}

TASK_DISPLAY: Dict[str, str] = {
    "g1_sac_wbt": "G1 WBT",
    "g1_walk_flat": "G1 Walk Flat",
    "go2_joystick_flat": "Go2 Joystick Flat",
    "g1_flip_tracking": "G1 Flip Tracking",
}

def _display_title(meta: Dict[str, Any], path: Path) -> str:
    method = str(meta.get("method") or "")
    task = str(meta.get("task") or "")
    if method or task:
        method_label = METHOD_DISPLAY.get(method, method)
        task_label = TASK_DISPLAY.get(task, task)
        return " ".join(part for part in (method_label, task_label) if part)
    return path.stem.replace("_", " ").title()


def _variant_key(run: Dict[str, Any]) -> str:
    variant = str(run.get("seed_group_variant") or run.get("variant") or run.get("run_name") or "")
    aliases = {
        "4090-1": "4090",
        "amp-4090": "4090",
        "amd_rocm": "8060S",
        "amd_rocm_amp": "8060S",
        "amd_rocm_no_amp": "8060S",
        "mujoco-m4": "m4",
    }
    return aliases.get(variant, variant or "default")


def _variant_color(run: Dict[str, Any]) -> str:
    variant = _variant_key(run)
    try:
        return platform_device_color(variant)
    except KeyError:
        return platform_device_color("default")


def _variant_label(run: Dict[str, Any]) -> str:
    variant = _variant_key(run)
    label = platform_device_display(variant)
    if label != variant:
        return label
    return variant.replace("_", " ").replace("-", " ").title()


def _load_payload(path: Path) -> Dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    runs = payload.get("runs", [])
    if not runs:
        raise ValueError(f"{path}: 'runs' is empty.")
    return payload


def _clean_run(run: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    time = np.asarray(run.get("time_seconds", []), dtype=np.float64)
    reward = np.asarray(run.get("reward_raw", []), dtype=np.float64)
    if time.size != reward.size or time.size == 0:
        raise ValueError(
            f"Run '{run.get('run_name', run.get('run_id', '?'))}' has "
            f"mismatched/empty arrays ({time.size} time, {reward.size} reward)."
        )
    mask = np.isfinite(time) & np.isfinite(reward)
    time = time[mask]
    reward = reward[mask]
    if time.size == 0:
        raise ValueError(f"Run '{run.get('run_name', '?')}' has no finite points.")
    order = np.argsort(time)
    return time[order], reward[order]


def _normalise_rewards(curves: List[Tuple[np.ndarray, np.ndarray]]) -> List[Tuple[np.ndarray, np.ndarray]]:
    reward_min = min(float(np.nanmin(reward)) for _, reward in curves)
    reward_max = max(float(np.nanmax(reward)) for _, reward in curves)
    scale = reward_max - reward_min
    if scale <= 0:
        scale = max(abs(reward_max), 1.0)
        reward_min = 0.0
    return [(time, (reward - reward_min) / scale) for time, reward in curves]


def _draw_task_figure(
    path: Path,
    out_path: Path,
    *,
    normalize_reward: bool,
    width: float,
    height: float,
) -> None:
    payload = _load_payload(path)
    meta = payload.get("meta", {})
    runs = payload["runs"]
    curves = [_clean_run(run) for run in runs]
    plot_curves = _normalise_rewards(curves) if normalize_reward else curves

    apply_unilab_style()
    matplotlib.rcParams.update(PLOT_FONT_SIZES)

    n_runs = len(runs)
    legend_cols = min(max(n_runs, 1), 6)
    legend_rows = (n_runs + legend_cols - 1) // legend_cols
    top_pad = 0.90 + 0.22 * legend_rows
    bottom_pad = 0.55
    left_pad = 0.72
    right_pad = 0.25
    fig_w = width + left_pad + right_pad
    fig_h = height + top_pad + bottom_pad

    fig, ax = plt.subplots(1, 1, figsize=(fig_w, fig_h))
    handles: List[Line2D] = []
    labels: List[str] = []
    max_end_min = 0.0

    for i, (run, (time, reward)) in enumerate(zip(runs, plot_curves)):
        time_min = time / 60.0
        color = _variant_color(run)
        label = _variant_label(run)
        ax.plot(
            time_min,
            reward,
            color=color,
            linewidth=1.6,
            linestyle="-",
            label=label,
        )
        ax.annotate(
            f"{time_min[-1]:.1f} min",
            xy=(time_min[-1], reward[-1]),
            xytext=(5, 3),
            textcoords="offset points",
            color=color,
            fontsize=PLOT_FONT_SIZES["legend.fontsize"],
            ha="left",
            va="bottom",
        )
        handles.append(Line2D([0], [0], color=color, linestyle="-", linewidth=1.8))
        labels.append(label)
        max_end_min = max(max_end_min, float(time_min[-1]))
        print(
            f"[{path.stem}] {run.get('run_name', run.get('run_id', '?'))}: "
            f"{len(time)} points, end {time_min[-1]:.2f} min, final reward {reward[-1]:.3f}"
        )

    fig.suptitle(
        _display_title(meta, path),
        y=1.0 - 0.10 / fig_h,
        fontsize=PLOT_FONT_SIZES["figure.titlesize"],
        fontweight="bold",
    )
    ax.set_xlabel("Training Time (minutes)")
    ax.set_ylabel("Mean Reward" + (" (normalized)" if normalize_reward else ""))
    if normalize_reward:
        ax.set_ylim(0.0, 1.05)
    ax.set_xlim(left=0, right=max(max_end_min * 1.18, 1.0))
    style_axes(ax)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(0.9)
    ax.tick_params(axis="both", which="major", width=0.8, length=3.5)

    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=legend_cols,
        bbox_to_anchor=(0.5, 1.0 - 0.42 / fig_h),
        columnspacing=0.9,
        handlelength=1.7,
        handletextpad=0.45,
        frameon=False,
    )
    fig.subplots_adjust(
        left=left_pad / fig_w,
        right=1.0 - right_pad / fig_w,
        bottom=bottom_pad / fig_h,
        top=1.0 - top_pad / fig_h,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved {out_path}")


def _input_paths(input_dir: Path, explicit_inputs: Iterable[Path]) -> List[Path]:
    paths = list(explicit_inputs)
    if input_dir:
        paths.extend(sorted(p for p in input_dir.glob("*.json") if p.name != "manifest.json"))
    unique: Dict[Path, None] = {}
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
        unique[path] = None
    return list(unique.keys())


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot one platform/device training-curve figure per algorithm+task JSON."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("benchmark/outputs/training_efficiency/wandb_by_algo_task"),
        help="Directory containing algorithm+task JSON files (default: wandb_by_algo_task).",
    )
    parser.add_argument(
        "--input",
        type=Path,
        action="append",
        default=[],
        help="Specific JSON to plot. May be repeated; combined with --input-dir.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("benchmark/outputs/training_efficiency/platform_curves"),
        help="Output directory for one figure per input JSON.",
    )
    parser.add_argument(
        "--format",
        choices=("pdf", "png"),
        default="pdf",
        help="Figure format (default: pdf).",
    )
    parser.add_argument(
        "--normalize-reward",
        action="store_true",
        help="Min/max normalise rewards within each figure, matching plot_training_efficiency.py.",
    )
    parser.add_argument("--panel-width", type=float, default=4.8, help="Axes drawing width in inches.")
    parser.add_argument("--panel-height", type=float, default=2.8, help="Axes drawing height in inches.")
    args = parser.parse_args()

    paths = _input_paths(args.input_dir, args.input)
    if not paths:
        raise SystemExit("No input JSON files found.")

    for path in paths:
        suffix = "_normalised" if args.normalize_reward else ""
        out_path = args.out_dir / f"{path.stem}{suffix}.{args.format}"
        _draw_task_figure(
            path,
            out_path,
            normalize_reward=args.normalize_reward,
            width=args.panel_width,
            height=args.panel_height,
        )


if __name__ == "__main__":
    main()
