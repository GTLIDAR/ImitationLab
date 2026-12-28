"""Standalone simulation, launch flags and Isaac Lab video helpers."""

from __future__ import annotations

import argparse
import functools
import importlib.util
import math
import re
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from imitationlab.cli_args import kebab_options

__all__ = [
    "add_launcher_args",
    "attach_video_recorder",
    "headless_visualizer_cfg",
    "hydra_task_config",
    "launch_task",
]

_NEWTON_GL_SOURCE = "visualizer:newton_gl"
"""Video source for a headless Newton GL visualizer: no Kit and no scene camera."""
_NEWTON_RTX_SOURCE = "visualizer:newton_rtx"
"""Video source for Newton's path tracer: materials, textures and soft shadows."""
VIDEO_RENDERERS = ("gl", "rtx")
_RTX_RENDER_SETTINGS = {
    # Converge each frame and denoise it: a clip, not an interactive view.
    "omni:rtx:pt:samplesPerPixel": ("UInt", 16),
    "omni:rtx:pt:denoising:enabled": ("Bool", True),
}

DEFAULT_CLIP_PREFIX = "clip"
"""Default clip file prefix of ``VideoRecorderCfg``: ``clip_0000.mp4``, ``clip_0001.mp4``."""

_LEGACY_CLIP_PREFIX = "rl-video"
"""Prefix of ``gym.wrappers.RecordVideo`` when it had no ``name_prefix``: ``rl-video-step-0.mp4``."""

_CLIP_PREFIX_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
"""Allowed clip prefix: a plain file name part, so a prefix cannot leave the video directory."""


def add_launcher_args(parser: argparse.ArgumentParser) -> None:
    """Accept historical headless argv while the config selects renderers."""
    from isaaclab.app import add_launcher_args as _add_launcher_args

    _add_launcher_args(parser)
    kebab_options(parser)
    for flag, default in (("--headless", True), ("--enable-cameras", False)):
        try:
            parser.add_argument(
                flag, action="store_true", default=default, help=argparse.SUPPRESS
            )
        except argparse.ArgumentError:
            pass  # the script already defines this flag


def launch_task(env_cfg: Any, args: argparse.Namespace | dict | None = None):
    """Finish scene and term selection after CLI, shard and recorder edits."""
    from isaaclab.app import launch_simulation

    if hasattr(env_cfg, "resolve"):
        env_cfg.resolve()
    if getattr(args, "assert_kitless", False):
        assert_standalone(env_cfg)
    return launch_simulation(env_cfg, args)


def assert_standalone(env_cfg: Any) -> None:
    """Check the Newton selection and imported runtime for --assert-kitless."""
    from isaaclab_newton.physics import NewtonCfg

    if not isinstance(env_cfg.sim.physics, NewtonCfg):
        raise RuntimeError("--assert-kitless requires Newton physics.")
    loaded = sorted(
        name for name in sys.modules if name in ("isaacsim", "carb", "omni.kit")
    )
    if loaded:
        raise RuntimeError(f"Unexpected Kit imports: {loaded}")


def hydra_task_config(task_name: str, agent_cfg_entry_point: str | None) -> Callable:
    """Decorate a function that receives the resolved task configs.

    Keeps the contract of the removed
    ``isaaclab_tasks.utils.hydra.hydra_task_config``: the decorated function is
    called as ``func(env_cfg, agent_cfg, *args, **kwargs)``. It is built on
    ``isaaclab_tasks.utils.resolve_task_config``.

    ``resolve_task_config`` reads the overrides from ``sys.argv[1:]`` when the
    wrapper runs, not when the decorator runs. A script must therefore remove
    its own flags first, as it did before: ``sys.argv = [sys.argv[0]] +
    hydra_args``. Then ``env.*`` and ``agent.*`` values, ``physics=NAME``,
    ``renderer=NAME``, and ``presets=NAME`` reach the configs. Any other
    override goes to Hydra.

    The old decorator ran ``func`` inside the Hydra job. This one runs it after
    Hydra returns. No script in this repo reads ``HydraConfig``, and an error
    in ``func`` now shows its normal traceback. The wrapper returns what
    ``func`` returns.
    """

    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            from isaaclab_tasks.utils import resolve_task_config

            env_cfg, agent_cfg = resolve_task_config(task_name, agent_cfg_entry_point)
            return func(env_cfg, agent_cfg, *args, **kwargs)

        return wrapper

    return decorator


def _center_env_block(num_envs: int, *, size: int = 4) -> list[int]:
    """Return env indices for a ``size x size`` block near the grid center.

    A small block keeps the frame capture cheap at any scale. The full-scene
    viewer needs about 18 s per frame at 8192 environments.
    """
    if num_envs <= size * size:
        return list(range(num_envs))
    grid_cols = max(math.ceil(math.sqrt(num_envs)), 1)
    center = (grid_cols // 2) * grid_cols + grid_cols // 2
    block = [
        index
        for row in range(size)
        for col in range(size)
        if 0 <= (index := center + row * grid_cols + col) < num_envs
    ]
    return block or list(range(min(size * size, num_envs)))


def _retire_stale_clips(
    out_dir: Path, output_filename_prefix: str = DEFAULT_CLIP_PREFIX
) -> list[Path]:
    """Rename the clips of earlier runs that have this prefix, so no ``*.mp4`` pattern finds them.

    ``VideoRecorder`` never overwrites: it numbers a new clip ``max(existing) + 1``.
    The old ``RecordVideo`` wrapper reused one file name. A reused directory
    would therefore keep the old clips next to the new ones, and a reader that
    takes the first ``*.mp4`` (even one that searches subdirectories) could
    report a stale clip. This function appends ``.superseded-<time>`` to each old
    file name. The data stays on disk. Nothing is deleted.

    Only the clips of this prefix are retired: ``<prefix>_*.mp4`` from the
    Isaac Lab recorder, and the file name that ``RecordVideo`` gave the same
    prefix (``<prefix>-step-*.mp4``, or ``rl-video-step-*.mp4`` for the default
    prefix). Several runs may therefore share one directory, each with its own
    prefix, and keep every clip. Files of other prefixes stay as they are.

    Returns:
        The new paths of the renamed files.
    """
    legacy_prefix = (
        _LEGACY_CLIP_PREFIX
        if output_filename_prefix == DEFAULT_CLIP_PREFIX
        else output_filename_prefix
    )
    # Match the index exactly: prefix "ours" must not take "ours_full_0000.mp4".
    own_clip = re.compile(
        rf"{re.escape(output_filename_prefix)}_\d{{4,}}\.mp4"
        rf"|{re.escape(legacy_prefix)}-step-\d+\.mp4"
    )
    stale = sorted(
        path
        for path in out_dir.glob("*.mp4")
        if path.is_file() and own_clip.fullmatch(path.name)
    )
    stamp = time.strftime("%Y%m%d_%H%M%S")
    retired = []
    for clip in stale:
        target = clip.with_name(f"{clip.name}.superseded-{stamp}")
        clip.rename(target)
        retired.append(target)
    return retired


def attach_video_recorder(
    env_cfg: Any,
    *,
    output_dir: str | Path,
    video_length: int,
    video_interval: int,
    output_filename_prefix: str = DEFAULT_CLIP_PREFIX,
    renderer: str = "gl",
    **camera_kwargs: Any,
) -> Path:
    """Record video from a headless Newton visualizer; return the output directory.

    ``renderer`` picks the Newton GL rasterizer (``gl``: fast, one flat color per
    shape) or Newton's path tracer (``rtx``: the assets' materials, textures and
    soft shadows under the scene's own lights, several times slower per frame).

    Replaces ``render_mode="rgb_array"`` with ``gym.wrappers.RecordVideo``. Call
    it on ``env_cfg`` before ``gym.make``. The env then records inside its
    ``step`` call. It writes ``<output_dir>/<output_filename_prefix>_0000.mp4``,
    ``<output_filename_prefix>_0001.mp4``, and so on. The default prefix is
    ``clip``. A new clip starts at the first step and then every
    ``video_interval`` steps. Use ``video_interval=0`` for one clip. Each clip
    holds ``video_length`` steps.

    ``output_dir`` may hold the clips of earlier runs. The function renames the
    ones that have the same prefix to ``<name>.mp4.superseded-<time>`` (see
    ``_retire_stale_clips``) and leaves the clips of other prefixes. Give each
    label its own prefix when several runs write into one directory. Without
    this, every run would write ``clip_0000.mp4`` and retire the clip of the
    run before it.

    Set the world count first, then attach the recorder before launch so the
    launcher sees all visualizers and the scene needs only one initialization.

    The function replaces ``env_cfg.video_recorders``
    and the ``newton_gl`` entry of ``env_cfg.sim.visualizer_cfgs``. Entries of
    other visualizer types stay. ``launch_simulation`` runs that visualizer
    headless, even when ``--visualizer`` selects it.

    The camera defaults to a static bird view: window 1280 x 720, ``eye`` (11, 11,
    7), ``lookat`` (0, 0, 0.8). It shows a 4 x 4 block of environments near the grid
    center, or all environments when there are 16 or fewer. Set
    ``env_cfg.scene.num_envs`` first. ``camera_kwargs`` go to
    :func:`headless_visualizer_cfg` and
    override these defaults, for example ``eye=...``, ``lookat=...``,
    ``window_width=...``, ``window_height=...``, ``show_collision=True`` or
    ``visible_env_indices=[...]``. ``headless`` is always ``True``.

    An ``rtx`` recorder must be attached before
    ``launch_simulation``: the launch turns the RTX viewer's camera into a scene
    camera, and a viewer added inside the ``with`` block has none.

    Note:
        The env must call ``recorder.step()`` for every entry of
        ``self.video_recorders`` in each step. The base ``ManagerBasedRLEnv.step``
        does. An env class that overrides ``step`` must do it itself.

    Args:
        env_cfg: Environment config to change in place.
        output_dir: Directory for the clips. The function creates it and renames
            the earlier clips that have the same prefix.
        video_length: Number of env steps in each clip.
        video_interval: Env steps between clip starts, or ``0`` for one clip.
        output_filename_prefix: File name prefix of the clips. A plain name part
            of letters, digits, ``.``, ``_`` and ``-``.
        **camera_kwargs: Extra visualizer fields (see :func:`headless_visualizer_cfg`).

    Returns:
        The absolute output directory. Print it, with the clip names, when the
        evaluation finishes: the retained video path must be visible on stdout.

    Raises:
        ImportError: If ``moviepy`` (``<2``) is missing.
        ValueError: If a clip timing value is out of range, or the prefix is not
            a plain name part.
    """
    if importlib.util.find_spec("moviepy") is None:
        raise ImportError(
            "Video recording needs moviepy<2 (Isaac Lab's 'video' extra); the "
            "Isaac Lab environment must include this dependency."
        )

    from isaaclab.envs.utils.video_recorder_cfg import VideoRecorderCfg

    if renderer not in VIDEO_RENDERERS:
        raise ValueError(
            f"renderer must be one of {VIDEO_RENDERERS}, got {renderer!r}."
        )
    rtx = renderer == "rtx"

    if not _CLIP_PREFIX_PATTERN.fullmatch(output_filename_prefix):
        raise ValueError(
            "output_filename_prefix must be a plain file name part (letters, digits, "
            f"'.', '_', '-'), got {output_filename_prefix!r}."
        )
    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    recorder_cfg = VideoRecorderCfg(
        source=_NEWTON_RTX_SOURCE if rtx else _NEWTON_GL_SOURCE,
        output_dir=str(out_dir),
        video_length=int(video_length),
        video_interval=int(video_interval),
        output_filename_prefix=output_filename_prefix,
    )
    recorder_cfg.validate_config()
    _retire_stale_clips(out_dir, output_filename_prefix)

    num_envs = int(getattr(env_cfg.scene, "num_envs", 16) or 16)
    visualizer_kwargs: dict[str, Any] = {
        "window_width": 1280,
        "window_height": 720,
        "eye": (11.0, 11.0, 7.0),
        "lookat": (0.0, 0.0, 0.8),
        "visible_env_indices": _center_env_block(num_envs),
        **camera_kwargs,
    }
    if rtx:
        # The scene USD owns the lighting; the settings converge and denoise each frame.
        visualizer_cfg = headless_visualizer_cfg(
            "rtx", render_settings=dict(_RTX_RENDER_SETTINGS), **visualizer_kwargs
        )
    else:
        # A headless capture needs no stream panel and no live plots.
        visualizer_cfg = headless_visualizer_cfg(
            "gl", streaming_view=False, enable_live_plots=False, **visualizer_kwargs
        )
    own_type = getattr(visualizer_cfg, "backend", visualizer_cfg).visualizer_type
    existing = env_cfg.sim.visualizer_cfgs
    if existing is None:
        existing = []
    elif not isinstance(existing, list):
        existing = [existing]
    kept = [
        rest for cfg in existing if (rest := _without_type(cfg, own_type)) is not None
    ]
    env_cfg.sim.visualizer_cfgs = kept + [visualizer_cfg]
    env_cfg.video_recorders = [recorder_cfg]
    load_visual_meshes(env_cfg)
    return out_dir


def headless_visualizer_cfg(
    renderer: str = "gl",
    *,
    window_width: int | None = None,
    window_height: int | None = None,
    **fields: Any,
) -> Any:
    """A headless Newton GL (``gl``) or RTX (``rtx``) ``VisualizerCfg``.

    ``window_width`` / ``window_height`` set ``window.size`` (the frame size of a
    recording; the other one keeps ``WindowCfg``'s default). Each other field
    goes to ``VisualizerCfg`` (``eye``, ``lookat``, ``visible_env_indices``,
    ``streaming_view`` ...) or to the backend config that declares it
    (``show_collision``, ``render_settings`` ...). ``headless`` is always
    ``True``.

    Raises:
        TypeError: For a field that neither config declares.
        ValueError: If ``renderer`` is not ``gl`` or ``rtx``.
    """
    from dataclasses import fields as dataclass_fields

    if renderer not in VIDEO_RENDERERS:
        raise ValueError(
            f"renderer must be one of {VIDEO_RENDERERS}, got {renderer!r}."
        )
    from isaaclab.visualizers.visualizer_cfg import VisualizerCfg, WindowCfg
    from isaaclab_visualizers.newton import NewtonGLBackendCfg

    backend_cls = NewtonGLBackendCfg
    view_names = {f.name for f in dataclass_fields(VisualizerCfg)} - {"backend"}
    backend_names = {f.name for f in dataclass_fields(backend_cls)} - {
        "class_type",
        "visualizer_type",
    }
    view: dict[str, Any] = {"headless": True}
    if window_width is not None or window_height is not None:
        if "window" in fields:
            raise TypeError("Pass either window or window_width / window_height.")
        default_width, default_height = WindowCfg().size
        view["window"] = WindowCfg(
            size=(
                int(default_width if window_width is None else window_width),
                int(default_height if window_height is None else window_height),
            )
        )
    backend: dict[str, Any] = {}
    if renderer == "rtx":
        backend["initial_renderer"] = "rtx"
    for name, value in fields.items():
        if name == "headless":
            continue
        if name in view_names:
            view[name] = value
        elif name in backend_names:
            backend[name] = value
        elif (
            renderer == "rtx"
            and name == "render_settings"
            and "rtx_render_settings" in backend_names
            and "rtx_render_settings" not in fields
        ):
            backend["rtx_render_settings"] = value
        else:
            raise TypeError(
                f"{name!r} is not a field of VisualizerCfg or {backend_cls.__name__}."
            )
    return VisualizerCfg(backend=backend_cls(**backend), **view)


def _visualizer_types(cfg: Any) -> set[str | None]:
    """The visualizer types a ``sim.visualizer_cfgs`` entry declares.

    The type lives on the backend, which may be a list (one viewer per backend)
    or empty (shared settings only).
    """
    backend = getattr(cfg, "backend", cfg)
    backends = backend if isinstance(backend, list) else [backend]
    return {
        getattr(backend, "visualizer_type", None) for backend in backends if backend
    }


def _without_type(cfg: Any, visualizer_type: str | None) -> Any:
    """``cfg`` without its ``visualizer_type`` viewer, or None when nothing is left.

    A declaration with several backends keeps its other backends; one without
    any backend (shared settings only) is kept as it is.
    """
    if visualizer_type not in _visualizer_types(cfg):
        return cfg
    backend = getattr(cfg, "backend", None)
    if isinstance(backend, list):
        rest = [
            b for b in backend if getattr(b, "visualizer_type", None) != visualizer_type
        ]
        return cfg.replace(backend=rest) if rest else None
    return None


def load_visual_meshes(env_cfg: Any) -> None:
    """Make Newton import the assets' visual meshes, so a video shows the robot.

    Newton imports visual-only meshes only when it thinks the run renders, and it
    decides that before a recorder's visualizer exists. Without them the video
    draws the collision shapes (convex hulls) instead of the robot. Every physics
    preset of ``env_cfg.sim.physics`` that has the switch turns it on.
    """
    physics = getattr(env_cfg.sim, "physics", None)
    if physics is None:
        return
    presets = (
        [physics]
        if hasattr(physics, "load_visual_shapes")
        else [p for p in vars(physics).values() if hasattr(p, "load_visual_shapes")]
    )
    for preset in presets:
        preset.load_visual_shapes = True
