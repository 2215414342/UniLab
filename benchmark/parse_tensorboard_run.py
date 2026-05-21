#!/usr/bin/env python3
"""Parse a single TensorBoard run into a self-describing JSON.

One invocation produces one JSON for one run. Use this when training logs are
in TensorBoard event files (typical for UniLab runs that don't push to wandb).
The output schema is intentionally per-run and independent of any downstream
plotter — collect multiple JSONs and have your plotting script decide how to
group them (e.g. as seeds of the same method).

Output JSON schema::

    {
      "meta": {
        "source": "tensorboard",
        "run_path": "/abs/path/to/run-logdir",
        "method": "<as supplied>",         # optional, may be null
        "task": "<as supplied>",           # optional, may be null
        "framework": "<as supplied>",      # optional, may be null
        "metric_tag": "reward/mean",
        "event_files": ["events.out.tfevents.123...", ...],
        "wall_time_origin_unix": 1715000000.0,
        "n_points": 519,
        "fetched_utc": "2026-05-14T..."
      },
      "data": {
        "time_seconds": [0.0, 1.2, ...],   # wall_time relative to t0
        "reward": [0.01, 0.05, ...],
        "step": [4, 5, ...]                # underlying training step
      }
    }

Example::

    # Single event-file or run directory
    uv run python benchmark/parse_tensorboard_run.py \\
        --run /path/to/logs/g1_walk/seed1 \\
        --metric "rollout/ep_rew_mean" \\
        --method unilab-fastsac \\
        --task g1_walk_flat \\
        --framework unilab \\
        --out benchmark/outputs/training_efficiency/tb_unilab_fastsac_seed1.json

    # If the run logged the same metric under several tags, list them and
    # the first one present wins.
    uv run python benchmark/parse_tensorboard_run.py --run <path> \\
        --metric "Train/mean_reward" "reward/mean" --out <json>
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


def _import_event_accumulator() -> Any:
    try:
        from tensorboard.backend.event_processing import event_accumulator  # type: ignore
    except ImportError as e:
        raise RuntimeError(
            "tensorboard is not importable. Install with `uv add tensorboard` "
            "(or pip install tensorboard) — typically already available wherever "
            "TensorBoard event files were produced."
        ) from e
    return event_accumulator


def _find_event_files(run_path: Path) -> List[Path]:
    """Return one or more event files under ``run_path``.

    ``run_path`` may be:
      - a single events.out.tfevents.* file (returned as-is), or
      - a directory containing one or more event files (recursed).
    """
    if run_path.is_file():
        if "tfevents" not in run_path.name:
            raise ValueError(
                f"--run points to a file that does not look like an event file: {run_path}"
            )
        return [run_path]
    if not run_path.is_dir():
        raise FileNotFoundError(f"--run does not exist: {run_path}")
    matches = sorted(run_path.rglob("events.out.tfevents.*"))
    if not matches:
        raise FileNotFoundError(
            f"No events.out.tfevents.* files found under {run_path}."
        )
    return matches


def _load_accumulator(run_dir: Path, event_accumulator: Any) -> Any:
    """EventAccumulator handles multi-shard event files within a single dir."""
    # size_guidance=0 means "keep all scalar points" — defaults downsample.
    acc = event_accumulator.EventAccumulator(
        str(run_dir),
        size_guidance={event_accumulator.SCALARS: 0},
    )
    acc.Reload()
    return acc


def _pick_metric_tag(available_tags: List[str], candidates: List[str]) -> str:
    for candidate in candidates:
        if candidate in available_tags:
            return candidate
    raise ValueError(
        f"None of {candidates} found among scalar tags. "
        f"Available tags include: {sorted(available_tags)[:20]}"
        + ("..." if len(available_tags) > 20 else "")
    )


def _parse_run(
    run_path: Path,
    metric_candidates: List[str],
    event_accumulator: Any,
) -> Dict[str, Any]:
    event_files = _find_event_files(run_path)
    accumulator_root = run_path if run_path.is_dir() else run_path.parent
    acc = _load_accumulator(accumulator_root, event_accumulator)

    scalar_tags = acc.Tags().get("scalars", [])
    metric_tag = _pick_metric_tag(scalar_tags, metric_candidates)
    events = acc.Scalars(metric_tag)
    if not events:
        raise RuntimeError(f"Metric '{metric_tag}' exists but has no points in {run_path}.")

    # Sort by wall_time so out-of-order writes (rare but possible) don't break
    # the monotonic-time assumption downstream consumers rely on.
    events = sorted(events, key=lambda ev: ev.wall_time)
    t0 = float(events[0].wall_time)
    time_seconds = [float(ev.wall_time) - t0 for ev in events]
    reward = [float(ev.value) for ev in events]
    step = [int(ev.step) for ev in events]

    return {
        "metric_tag": metric_tag,
        "event_files": [str(p) for p in event_files],
        "wall_time_origin_unix": t0,
        "data": {
            "time_seconds": time_seconds,
            "reward": reward,
            "step": step,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Parse a single TensorBoard run (directory or event file) into a JSON."
    )
    parser.add_argument(
        "--run",
        type=Path,
        required=True,
        help="Path to a run directory (recursively scanned for events.out.tfevents.*) "
        "or a single event file.",
    )
    parser.add_argument(
        "--metric",
        nargs="+",
        required=True,
        help="Scalar tag(s) to fetch as the reward signal. If multiple are given, "
        "the first one present in this run wins. Example: 'rollout/ep_rew_mean'.",
    )
    parser.add_argument(
        "--method",
        default=None,
        help="Optional method label (e.g. 'unilab-fastsac') stored in meta for "
        "downstream grouping. Not used for parsing.",
    )
    parser.add_argument(
        "--task",
        default=None,
        help="Optional task tag (e.g. 'g1_walk_flat') stored in meta. Not used for parsing.",
    )
    parser.add_argument(
        "--framework",
        default=None,
        help="Optional framework tag (e.g. 'unilab', 'flashsac-original'). Not used for parsing.",
    )
    parser.add_argument("--out", type=Path, required=True, help="Output JSON path.")
    args = parser.parse_args()

    event_accumulator = _import_event_accumulator()

    parsed = _parse_run(args.run.resolve(), args.metric, event_accumulator)

    payload = {
        "meta": {
            "source": "tensorboard",
            "run_path": str(args.run.resolve()),
            "method": args.method,
            "task": args.task,
            "framework": args.framework,
            "metric_tag": parsed["metric_tag"],
            "metric_candidates": args.metric,
            "event_files": parsed["event_files"],
            "wall_time_origin_unix": parsed["wall_time_origin_unix"],
            "n_points": len(parsed["data"]["time_seconds"]),
            "fetched_utc": datetime.now(timezone.utc).isoformat(),
        },
        "data": parsed["data"],
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    final_t = parsed["data"]["time_seconds"][-1] if parsed["data"]["time_seconds"] else 0.0
    print(
        f"Parsed {parsed['metric_tag']} from {args.run} "
        f"({payload['meta']['n_points']} points, "
        f"wall-time {final_t:.1f}s) -> {args.out}"
    )


if __name__ == "__main__":
    main()
