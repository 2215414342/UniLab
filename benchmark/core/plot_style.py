"""Shared matplotlib plotting style for benchmark figures.

Call :func:`apply_unilab_style` once at top-level to install the shared
rcParams (Arial font family, hidden top/right spines, dashed grey grid,
PDF font embedding). Then call :func:`style_axes` on every Axes after
content is drawn to enforce the per-axes finish (spines, grid, Arial
tick labels).

This module deliberately stays free of side-effect configuration such as
font sizes, figure widths, or layout padding — those decisions vary per
figure and should live in the script that owns the figure.

Backend identifiers are canonical lowercase names. Aggregation layers
should normalise raw backend strings from benchmark JSONs (e.g. the
mj_step script emits ``rollout_16t`` / ``numpy`` / ``mlx_native``) to
the canonical keys in :data:`BACKEND_ORDER` before look-up here.
"""

from __future__ import annotations

from typing import Iterable

import matplotlib as mpl

# --- Grid styling.
GRID_COLOR: str = "#B0B0B0"
GRID_LINESTYLE: tuple = (0, (4, 4))  # short dashes
GRID_LINEWIDTH: float = 0.8
GRID_ALPHA: float = 0.6

# --- Axis spine styling.
AXIS_LINEWIDTH: float = 1.6
TICK_LINEWIDTH: float = 1.4
TICK_LENGTH_MAJOR: float = 5.0

# --- Backend palette. Order is the canonical display order in legends and
# bar groups; colours are light/low-saturation Arial-friendly tones.
BACKEND_ORDER: tuple[str, ...] = (
    "unilab-mujoco",
    "motrixsim",
    "isaacsim",
    "isaacgym",
    "genesis",
    "mjwarp",
)

BACKEND_DISPLAY_NAMES: dict[str, str] = {
    "unilab-mujoco": "UniLab (MuJoCo)",
    "motrixsim": "UniLab (MotrixSim)",
    "isaacsim": "Isaac Sim",
    "isaacgym": "Isaac Gym",
    "genesis": "Genesis",
    "mjwarp": "MJWarp",
}

BACKEND_COLORS: dict[str, str] = {
    # Six distinct hues at matched high lightness (~80%) and reduced
    # saturation: every backend gets its own colour but at low-energy pastel
    # intensities so a 6-bar group doesn't tire the eye. UniLab keeps the
    # purple anchor (lightened); Isaac Gym keeps a near-neutral grey so it
    # reads as the reference baseline.
    "unilab-mujoco": "#DACFE5",  # very light purple — UniLab brand
    "motrixsim": "#A7B4DF",      # very light peach — UniLab (MotrixSim)
    "isaacsim": "#A3E4A8",       # very light mint green
    "isaacgym": "#A6E2E4",       # very light neutral grey, matched lightness
    "genesis": "#F5DBB6",        # very light periwinkle blue
    "mjwarp": "#F8BFBB",         # very light pink
}

BACKEND_HATCHES: dict[str, str] = {
    # All solid in this palette — six distinct hues already separate the
    # bars without needing hatches. Kept as an explicit dict so callers can
    # still query backend_hatch() uniformly.
    "unilab-mujoco": "",
    "motrixsim": "",
    "isaacsim": "",
    "isaacgym": "",
    "genesis": "",
    "mjwarp": "",
}


# --- Training-method palette. Independent of the physics-backend palette
# above because the two are different axes (physics simulator vs RL training
# framework). UniLab variants share the same purple — at most one UniLab
# variant appears in any single training-efficiency comparison plot.
TRAINING_METHOD_ORDER: tuple[str, ...] = (
    "unilab-fastsac",
    "unilab-flashsac",
    "holosoma",
    "flashsac-original",
    "mjlab-ppo",
)

TRAINING_METHOD_DISPLAY_NAMES: dict[str, str] = {
    "unilab-fastsac": "UniLab (FastSAC)",
    "unilab-flashsac": "UniLab (FlashSAC)",
    "holosoma": "Holosoma",
    "flashsac-original": "FlashSAC (original)",
    "mjlab-ppo": "MJLab (PPO)",
}

TRAINING_METHOD_COLORS: dict[str, str] = {
    # Low-saturation / mid-lightness palette: still soft enough for a paper
    # figure, but every hue is now distinct from the panel background and
    # readable at small marker / annotation sizes. Previous pastel values
    # (#DACFE5 etc.) washed out end-of-curve "X.X min" labels when printed.
    "unilab-fastsac": "#7A6EC2",   # muted blue-violet — UniLab (FastSAC)
    "unilab-flashsac": "#9A82B8",  # muted purple — UniLab (FlashSAC)
    "holosoma": "#5FB36A",         # muted green
    "flashsac-original": "#4FB6BA",  # muted teal
    "mjlab-ppo": "#E0A86A",        # muted orange
}

# --- Platform/device palette for training-curve comparisons. These colours are
# shared across PPO, SAC, and other algorithms so a given device reads the same
# in every per-task platform plot.
PLATFORM_DEVICE_ORDER: tuple[str, ...] = (
    "4090",
    "8060S",
    "7900",
    "m4",
    "m5",
    "neo",
)

PLATFORM_DEVICE_DISPLAY_NAMES: dict[str, str] = {
    "4090": "RTX 4090",
    "8060S": "8060S",
    "7900": "7900",
    "m4": "M4",
    "m5": "M5",
    "neo": "Neo",
    "default": "Default",
}

PLATFORM_DEVICE_COLORS: dict[str, str] = {
    "4090": "#7A6EC2",   # muted blue-violet
    "8060S": "#4FB6BA",  # muted teal
    "7900": "#C44E52",   # muted red
    "m4": "#5FB36A",     # muted green
    "m5": "#E0A86A",     # muted orange
    "neo": "#9A82B8",    # muted purple
    "default": "#6E6E6E",
}


def platform_device_color(device: str) -> str:
    if device not in PLATFORM_DEVICE_COLORS:
        raise KeyError(
            f"Unknown platform device '{device}'. Expected one of "
            f"{list(PLATFORM_DEVICE_COLORS)}."
        )
    return PLATFORM_DEVICE_COLORS[device]


def platform_device_display(device: str) -> str:
    return PLATFORM_DEVICE_DISPLAY_NAMES.get(device, device)


def training_method_color(method: str) -> str:
    if method not in TRAINING_METHOD_COLORS:
        raise KeyError(
            f"Unknown training method '{method}'. Expected one of "
            f"{list(TRAINING_METHOD_ORDER)}."
        )
    return TRAINING_METHOD_COLORS[method]


def training_method_display(method: str) -> str:
    return TRAINING_METHOD_DISPLAY_NAMES.get(method, method)


def apply_unilab_style() -> None:
    """Apply the shared no-side-effect rcParams.

    Sets font family (Arial), normal weight, hidden top/right spines, axis line
    widths, tick direction, dashed grey grid, and PDF font embedding —
    deliberately does NOT touch font sizes or figure dimensions. Each script
    is responsible for its own figsize and font-size decisions.

    Idempotent — safe to call multiple times.
    """
    mpl.rcParams.update(
        {
            "font.family": "Arial",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.weight": "normal",
            "axes.titleweight": "normal",
            "axes.labelweight": "normal",
            "axes.linewidth": AXIS_LINEWIDTH,
            "axes.edgecolor": "black",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.major.width": TICK_LINEWIDTH,
            "ytick.major.width": TICK_LINEWIDTH,
            "xtick.major.size": TICK_LENGTH_MAJOR,
            "ytick.major.size": TICK_LENGTH_MAJOR,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "legend.frameon": False,
            "grid.color": GRID_COLOR,
            "grid.linestyle": GRID_LINESTYLE,
            "grid.linewidth": GRID_LINEWIDTH,
            "grid.alpha": GRID_ALPHA,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def style_axes(ax) -> None:
    """Apply per-axes finishing touches: spines, grid, Arial tick labels.

    Call after content has been drawn on ``ax``. Idempotent.
    """
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(AXIS_LINEWIDTH)
    ax.spines["bottom"].set_linewidth(AXIS_LINEWIDTH)
    ax.tick_params(
        axis="both",
        which="major",
        width=TICK_LINEWIDTH,
        length=TICK_LENGTH_MAJOR,
    )
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontfamily("Arial")
    ax.yaxis.grid(
        True,
        which="major",
        color=GRID_COLOR,
        linestyle=GRID_LINESTYLE,
        linewidth=GRID_LINEWIDTH,
        alpha=GRID_ALPHA,
    )
    ax.xaxis.grid(False)
    ax.set_axisbelow(True)


def backend_color(backend: str) -> str:
    if backend not in BACKEND_COLORS:
        raise KeyError(
            f"Unknown backend '{backend}'. Expected one of {list(BACKEND_ORDER)}."
        )
    return BACKEND_COLORS[backend]


def backend_hatch(backend: str) -> str:
    return BACKEND_HATCHES.get(backend, "")


def backend_display(backend: str) -> str:
    return BACKEND_DISPLAY_NAMES.get(backend, backend)


def ordered_backends(backends: Iterable[str]) -> list[str]:
    """Return ``backends`` sorted into canonical :data:`BACKEND_ORDER`."""
    backend_set = set(backends)
    return [b for b in BACKEND_ORDER if b in backend_set]
