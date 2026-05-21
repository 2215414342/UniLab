#!/usr/bin/env python3
"""Fetch wandb run histories and persist them as JSON for downstream plotters.

Outputs a single JSON file describing one *method* (e.g. "unilab-fastsac"),
which may contain multiple seed runs. The schema is intentionally raw —
no normalisation, no smoothing, no seed aggregation. The plotter is the
one that decides how to interpret the data.

JSON schema::

    {
      "meta": {
        "method": "unilab-fastsac",
        "project": "<entity>/<project>",
        "metric_key": "rollout/ep_rew_mean",
        "time_metric_key": "_runtime",
        "n_runs": 3,
        "fetched_utc": "2026-05-13T...",
        "task": "g1_walk_flat",
        "samples_arg": 5000
      },
      "runs": [
        {
          "run_id": "abc123",
          "run_name": "g1_walk_flat_seed0",
          "time_seconds": [0.0, 1.2, ...],
          "reward_raw": [0.01, 0.05, ...]
        },
        ...
      ]
    }

Example::

    uv run python benchmark/parse_wandb_runs.py \\
        --project unilabsim/G1WalkFlat \\
        --method unilab-fastsac \\
        --task g1_walk_flat \\
        --runs <id1> <id2> <id3> \\
        --metric "rollout/ep_rew_mean" \\
        --out benchmark/outputs/training_efficiency/unilab_fastsac.json
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List


def _import_wandb_api() -> Any:
    try:
        import wandb  # type: ignore[import-not-found]
    except ImportError as e:
        raise RuntimeError(
            "wandb is not importable. Install with `uv add wandb` (or pip) and "
            "make sure you are logged in (`wandb login`)."
        ) from e
    return wandb.Api()


def _fetch_run_history(
    api: Any,
    project: str,
    run_id: str,
    metric_key: str,
    time_metric_key: str,
    samples: int,
) -> Dict[str, Any]:
    run = api.run(f"{project}/{run_id}")
    keys = [metric_key, time_metric_key]
    # history(samples=...) downsamples server-side; pass a generous default so
    # short runs are returned in full and long ones still come back in <1s.
    rows = run.history(keys=keys, samples=samples, pandas=False)

    time_seconds: List[float] = []
    reward_raw: List[float] = []
    for row in rows:
        t = row.get(time_metric_key)
        r = row.get(metric_key)
        # wandb may emit None for steps that did not log this scalar — drop those.
        if t is None or r is None:
            continue
        time_seconds.append(float(t))
        reward_raw.append(float(r))

    if not time_seconds:
        raise RuntimeError(
            f"Run {project}/{run_id} returned no points for "
            f"metric='{metric_key}' / time='{time_metric_key}'. "
            "Check that the metric was actually logged for this run."
        )

    # wandb history is monotonic in step but not necessarily strictly increasing
    # in _runtime when retries happen. Sort defensively so the plotter can
    # assume non-decreasing time.
    paired = sorted(zip(time_seconds, reward_raw), key=lambda pair: pair[0])
    time_seconds = [pair[0] for pair in paired]
    reward_raw = [pair[1] for pair in paired]

    return {
        "run_id": run_id,
        "run_name": run.name,
        "time_seconds": time_seconds,
        "reward_raw": reward_raw,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch wandb run histories into a JSON consumable by plot_training_efficiency.py."
    )
    parser.add_argument(
        "--project",
        required=True,
        help="wandb path in '<entity>/<project>' form, e.g. 'unilabsim/G1WalkFlat'.",
    )
    parser.add_argument(
        "--method",
        required=True,
        help="Canonical method key for downstream colouring. "
        "Must match a key in plot_style.TRAINING_METHOD_COLORS (or a custom one).",
    )
    parser.add_argument(
        "--runs",
        nargs="+",
        required=True,
        help="One or more wandb run IDs (typically different seeds of the same method).",
    )
    parser.add_argument(
        "--metric",
        default="rollout/ep_rew_mean",
        help="wandb scalar key to fetch as the reward signal. Default: rollout/ep_rew_mean.",
    )
    parser.add_argument(
        "--time-metric",
        default="_runtime",
        help="wandb scalar key giving training wall-clock time in seconds. Default: _runtime.",
    )
    parser.add_argument(
        "--task",
        default=None,
        help="Optional task tag stored in meta (e.g. 'g1_walk_flat') — informational only.",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=5000,
        help="wandb history samples to request per run; server downsamples to this. "
        "Default 5000 (plenty for plotting).",
    )
    parser.add_argument("--out", type=Path, required=True, help="Output JSON path.")
    args = parser.parse_args()

    api = _import_wandb_api()

    runs_payload: List[Dict[str, Any]] = []
    for run_id in args.runs:
        print(f"Fetching {args.project}/{run_id} ...", flush=True)
        runs_payload.append(
            _fetch_run_history(
                api=api,
                project=args.project,
                run_id=run_id,
                metric_key=args.metric,
                time_metric_key=args.time_metric,
                samples=args.samples,
            )
        )
        print(
            f"  -> {len(runs_payload[-1]['time_seconds'])} points, "
            f"wall-time {runs_payload[-1]['time_seconds'][-1]:.1f}s"
        )

    payload = {
        "meta": {
            "method": args.method,
            "project": args.project,
            "metric_key": args.metric,
            "time_metric_key": args.time_metric,
            "n_runs": len(runs_payload),
            "fetched_utc": datetime.now(timezone.utc).isoformat(),
            "task": args.task,
            "samples_arg": args.samples,
        },
        "runs": runs_payload,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
