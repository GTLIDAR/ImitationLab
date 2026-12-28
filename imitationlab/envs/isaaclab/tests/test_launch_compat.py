"""Standalone Isaac Lab launcher and recorder integration."""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
import textwrap
import types
from pathlib import Path

import gymnasium as gym
import isaaclab.app
import pytest
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
from imitationlab.runners import launch_compat
from isaaclab_newton.physics import NewtonCfg

TASK_ID = "LaunchCompatProbe-v0"
REPO_ROOT = Path(__file__).resolve().parents[4]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    launch_compat.add_launcher_args(parser)
    return parser


def test_legacy_launcher_flags_are_accepted_and_hidden():
    parser = _parser()
    args, rest = parser.parse_known_args(
        ["--headless", "--enable-cameras", "--device", "cpu", "env.scene.num_envs=16"]
    )
    assert args.headless is True
    assert args.enable_cameras is True
    assert args.device == "cpu"
    assert rest == ["env.scene.num_envs=16"]

    defaults, _ = parser.parse_known_args([])
    assert defaults.headless is True
    assert defaults.enable_cameras is False

    help_text = parser.format_help()
    assert "--headless" not in help_text
    assert "--enable-cameras" not in help_text
    assert "--visualizer" in help_text


def test_script_flag_defined_before_the_call_wins():
    parser = argparse.ArgumentParser()
    parser.add_argument("--headless", action="store_true", default=False)
    launch_compat.add_launcher_args(parser)
    args, _ = parser.parse_known_args([])
    assert args.headless is False
    assert args.enable_cameras is False


def test_preset_cli_keeps_hydra_tokens_next_to_legacy_flags():
    from isaaclab_tasks.utils import setup_preset_cli

    args, remaining = setup_preset_cli(
        _parser(),
        [
            "--headless",
            "--visualizer",
            "newton_gl",
            "physics=newton_mjwarp",
            "env.scene.num_envs=16",
            "agent.logger.backend=",
        ],
    )
    hydra_tokens = [
        "physics=newton_mjwarp",
        "env.scene.num_envs=16",
        "agent.logger.backend=",
    ]
    # The flag becomes a preset selector that resolve_task_config applies.
    assert not hasattr(args, "visualizer")
    assert remaining == [*hydra_tokens, "visualizer=newton_gl"]


@configclass
class _SceneCfg:
    num_envs: int = 4


@configclass
class _EnvCfg:
    scene: _SceneCfg = _SceneCfg()
    sim: SimulationCfg = SimulationCfg(physics=NewtonCfg())
    decimation: int = 2


@configclass
class _AgentCfg:
    seed: int = 0


class _Probe:
    """Register a tiny task so the real ``resolve_task_config`` runs."""

    def __enter__(self):
        gym.register(
            id=TASK_ID,
            entry_point="gymnasium.envs.classic_control:CartPoleEnv",
            kwargs={"env_cfg_entry_point": _EnvCfg, "probe_cfg_entry_point": _AgentCfg},
        )
        return self

    def __exit__(self, *exc):
        gym.registry.pop(TASK_ID, None)


@pytest.fixture
def probe_task():
    with _Probe():
        yield


@pytest.fixture
def restored_logging():
    """Hydra replaces the root handlers; put the original ones back."""
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    yield
    for handler in list(root.handlers):
        if handler not in handlers:
            handler.close()
    root.handlers[:] = handlers
    root.setLevel(level)


def test_hydra_task_config_passes_configs_and_overrides(monkeypatch, probe_task):
    monkeypatch.setattr(
        sys,
        "argv",
        ["prog", "env.scene.num_envs=16", "agent.seed=7", "env.decimation=3"],
    )

    @launch_compat.hydra_task_config(TASK_ID, "probe_cfg_entry_point")
    def main(env_cfg, agent_cfg, label, *, scale=1):
        """Docstring is kept."""
        return env_cfg, agent_cfg, label, scale

    assert main.__name__ == "main"
    assert main.__doc__ == "Docstring is kept."
    env_cfg, agent_cfg, label, scale = main("tag", scale=2)
    assert isinstance(env_cfg, _EnvCfg)
    assert isinstance(agent_cfg, _AgentCfg)
    assert env_cfg.scene.num_envs == 16
    assert env_cfg.decimation == 3
    assert agent_cfg.seed == 7
    assert (label, scale) == ("tag", 2)
    # The caller owns sys.argv; the decorator leaves it as it found it.
    assert sys.argv[1] == "env.scene.num_envs=16"


def test_hydra_task_config_reads_argv_when_called_not_when_decorated(
    monkeypatch, probe_task
):
    monkeypatch.setattr(sys, "argv", ["prog"])

    @launch_compat.hydra_task_config(TASK_ID, "probe_cfg_entry_point")
    def main(env_cfg, agent_cfg):
        return env_cfg.scene.num_envs

    assert main() == 4
    monkeypatch.setattr(sys, "argv", ["prog", "env.scene.num_envs=9"])
    assert main() == 9


def test_hydra_task_config_applies_typed_physics_selector(monkeypatch, probe_task):
    # The probe env has no `physics` preset, so a typed selector must fail
    # loudly instead of being dropped.
    monkeypatch.setattr(sys, "argv", ["prog", "physics=newton_mjwarp"])

    @launch_compat.hydra_task_config(TASK_ID, "probe_cfg_entry_point")
    def main(env_cfg, agent_cfg):
        raise AssertionError("must not run")

    with pytest.raises(ValueError, match="newton_mjwarp"):
        main()


def test_hydra_task_config_runs_hydra_for_other_overrides(
    monkeypatch, tmp_path, probe_task, restored_logging
):
    run_dir = tmp_path / "hydra_run"
    monkeypatch.setattr(
        sys, "argv", ["prog", f"hydra.run.dir={run_dir}", "env.scene.num_envs=5"]
    )
    monkeypatch.chdir(tmp_path)

    @launch_compat.hydra_task_config(TASK_ID, "probe_cfg_entry_point")
    def main(env_cfg, agent_cfg):
        return env_cfg.scene.num_envs

    assert main() == 5
    assert (run_dir / ".hydra").is_dir()


def _launch_args(*argv: str) -> argparse.Namespace:
    args, _ = _parser().parse_known_args(list(argv))
    return args


def test_native_launcher_resolves_task_before_starting(monkeypatch):
    calls = []
    cfg = _EnvCfg()
    cfg.resolve = lambda: calls.append(("resolve", cfg.scene.num_envs))
    cfg.scene.num_envs = 7
    args = _launch_args("--device", "cpu")

    def launch(actual, options):
        assert actual is cfg and options is args
        calls.append(("launch", actual.scene.num_envs))

    monkeypatch.setattr(isaaclab.app, "launch_simulation", launch)
    launch_compat.launch_task(cfg, args)
    assert calls == [("resolve", 7), ("launch", 7)]


def test_native_validation_preserves_resolved_physics():
    cfg = _EnvCfg()
    nodes = isaaclab.app.validate_launch(cfg, {"physics": "newton_mjwarp"})
    assert any(node is cfg.sim for node in nodes)
    assert any(node is cfg.sim.physics for node in nodes)


def _video_cfg(num_envs: int) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        scene=types.SimpleNamespace(num_envs=num_envs),
        sim=SimulationCfg(physics=NewtonCfg()),
        video_recorders=[],
    )


def test_attach_video_recorder_builds_recorder_and_headless_visualizer(tmp_path):
    cfg = _video_cfg(num_envs=8)
    out_dir = launch_compat.attach_video_recorder(
        cfg, output_dir=tmp_path / "videos", video_length=120, video_interval=0
    )
    assert out_dir == (tmp_path / "videos").resolve()
    assert out_dir.is_absolute() and out_dir.is_dir()

    (recorder,) = cfg.video_recorders
    assert recorder.source == "visualizer:newton_gl"
    assert recorder.output_dir == str(out_dir)
    assert (recorder.video_length, recorder.video_interval) == (120, 0)

    # SimulationCfg's default declaration (settings only, no backend) stays;
    # --viz expands it, and the simulation builds no viewer from it.
    from isaaclab_visualizers.newton import NewtonGLBackendCfg

    settings_only, visualizer = cfg.sim.visualizer_cfgs
    assert settings_only.backend == []
    assert visualizer.backend.visualizer_type == NewtonGLBackendCfg().visualizer_type
    assert visualizer.headless is True
    assert visualizer.visible_env_indices == list(range(8))
    assert tuple(visualizer.window.size) == (1280, 720)
    # A recorded run draws the robot's visual meshes, not its colliders.
    assert cfg.sim.physics.load_visual_shapes is True


def test_attach_video_recorder_takes_camera_overrides_and_keeps_other_visualizers(
    tmp_path,
):
    from isaaclab.visualizers.visualizer_cfg import VisualizerCfg
    from isaaclab_visualizers.newton import NewtonGLBackendCfg
    from isaaclab_visualizers.rerun import RerunBackendCfg

    cfg = _video_cfg(num_envs=4096)
    old_gl = VisualizerCfg(backend=NewtonGLBackendCfg(), eye=(1.0, 1.0, 1.0))
    other = VisualizerCfg(backend=RerunBackendCfg())
    cfg.sim.visualizer_cfgs = [old_gl, other]

    launch_compat.attach_video_recorder(
        cfg,
        output_dir=tmp_path,
        video_length=50,
        video_interval=1000,
        eye=(3.0, 3.0, 2.0),
        lookat=(0.0, 0.0, 1.0),
        window_width=640,
        window_height=480,
        headless=False,
    )
    assert cfg.sim.visualizer_cfgs[0] is other
    visualizer = cfg.sim.visualizer_cfgs[1]
    assert visualizer is not old_gl and len(cfg.sim.visualizer_cfgs) == 2
    assert visualizer.eye == (3.0, 3.0, 2.0)
    assert visualizer.lookat == (0.0, 0.0, 1.0)
    assert tuple(visualizer.window.size) == (640, 480)
    assert visualizer.headless is True
    visible = visualizer.visible_env_indices
    assert visible is not None and len(visible) == 16
    assert all(0 <= index < 4096 for index in visible)
    assert cfg.video_recorders[0].video_interval == 1000


def test_attach_video_recorder_retires_clips_of_earlier_runs(tmp_path):
    """A reused directory must hold only the clips of the new run."""
    (tmp_path / "clip_0000.mp4").write_bytes(b"old")
    (tmp_path / "rl-video-step-0.mp4").write_bytes(b"older")
    (tmp_path / "notes.txt").write_text("keep")

    launch_compat.attach_video_recorder(
        _video_cfg(4), output_dir=tmp_path, video_length=10, video_interval=0
    )

    # No ``*.mp4`` pattern finds an old clip, not even a recursive search.
    assert list(tmp_path.rglob("*.mp4")) == []
    assert (tmp_path / "notes.txt").read_text() == "keep"
    retired = sorted(path.name for path in tmp_path.glob("*.superseded-*"))
    assert [name.split(".superseded-")[0] for name in retired] == [
        "clip_0000.mp4",
        "rl-video-step-0.mp4",
    ]
    (old_clip,) = tmp_path.glob("clip_0000.mp4.superseded-*")
    assert old_clip.read_bytes() == b"old"


def test_attach_video_recorder_leaves_a_clean_directory_alone(tmp_path):
    launch_compat.attach_video_recorder(
        _video_cfg(4), output_dir=tmp_path, video_length=10, video_interval=0
    )
    assert list(tmp_path.iterdir()) == []


def test_attach_video_recorder_gives_each_prefix_its_own_clip_names(tmp_path):
    """Labels that share one directory keep each other's clips."""
    launch_compat.attach_video_recorder(
        _video_cfg(4),
        output_dir=tmp_path,
        video_length=10,
        video_interval=0,
        output_filename_prefix="kneel_ours",
    )
    (tmp_path / "kneel_ours_0000.mp4").write_bytes(b"ours, first run")

    cfg = _video_cfg(4)
    launch_compat.attach_video_recorder(
        cfg,
        output_dir=tmp_path,
        video_length=10,
        video_interval=0,
        output_filename_prefix="kneel_sonic",
    )
    (tmp_path / "kneel_sonic_0000.mp4").write_bytes(b"sonic")
    assert cfg.video_recorders[0].output_filename_prefix == "kneel_sonic"
    # The second label did not touch the first label's clip.
    assert (tmp_path / "kneel_ours_0000.mp4").read_bytes() == b"ours, first run"

    # A longer label that starts with another label is a different label.
    launch_compat.attach_video_recorder(
        _video_cfg(4),
        output_dir=tmp_path,
        video_length=10,
        video_interval=0,
        output_filename_prefix="kneel_ours_full",
    )
    (tmp_path / "kneel_ours_full_0000.mp4").write_bytes(b"full")
    launch_compat.attach_video_recorder(
        _video_cfg(4),
        output_dir=tmp_path,
        video_length=10,
        video_interval=0,
        output_filename_prefix="kneel_ours",
    )
    # A rerun of the first label retires only its own clip.
    assert not (tmp_path / "kneel_ours_0000.mp4").exists()
    assert list(tmp_path.glob("kneel_ours_0000.mp4.superseded-*"))
    assert (tmp_path / "kneel_ours_full_0000.mp4").read_bytes() == b"full"
    assert (tmp_path / "kneel_sonic_0000.mp4").read_bytes() == b"sonic"


def test_attach_video_recorder_retires_the_old_name_of_a_label(tmp_path):
    (tmp_path / "kneel_ours-step-0.mp4").write_bytes(b"old RecordVideo name")
    (tmp_path / "kneel_sonic-step-0.mp4").write_bytes(b"other label")

    launch_compat.attach_video_recorder(
        _video_cfg(4),
        output_dir=tmp_path,
        video_length=10,
        video_interval=0,
        output_filename_prefix="kneel_ours",
    )

    assert not (tmp_path / "kneel_ours-step-0.mp4").exists()
    assert (tmp_path / "kneel_sonic-step-0.mp4").exists()


@pytest.mark.parametrize("prefix", ["", "../escape", "a/b", ".hidden", "with space"])
def test_attach_video_recorder_rejects_a_prefix_that_is_not_a_name_part(
    tmp_path, prefix
):
    with pytest.raises(ValueError, match="output_filename_prefix"):
        launch_compat.attach_video_recorder(
            _video_cfg(4),
            output_dir=tmp_path,
            video_length=10,
            video_interval=0,
            output_filename_prefix=prefix,
        )


def test_attach_video_recorder_rejects_bad_clip_timing(tmp_path):
    with pytest.raises(ValueError, match="video_length"):
        launch_compat.attach_video_recorder(
            _video_cfg(4), output_dir=tmp_path, video_length=0, video_interval=0
        )


def test_attached_recorder_survives_the_launcher_scan(tmp_path):
    """The launcher must keep the recorder and its headless GL visualizer.

    Without ``--visualizer`` the simulation builds the configured visualizers,
    so the recorder finds its ``newton_gl`` source. The launch writes the
    recorder source in its canonical ``viz:`` form.
    """
    cfg = _video_cfg(num_envs=4)
    launch_compat.attach_video_recorder(
        cfg, output_dir=tmp_path, video_length=10, video_interval=0, eye=(2.0, 2.0, 2.0)
    )
    from isaaclab.app import validate_launch
    from isaaclab_visualizers.newton import NewtonGLBackendCfg

    expected_viz_type = NewtonGLBackendCfg().visualizer_type
    args = _launch_args()
    isaaclab.app.validate_launch(cfg, vars(args))
    assert cfg.video_recorders[0].source == f"viz:{expected_viz_type}"
    assert validate_launch(cfg, vars(args))
    (visualizer,) = cfg.sim.visualizer_cfgs
    assert visualizer.backend.visualizer_type == expected_viz_type
    assert visualizer.headless is True
    assert visualizer.eye == (2.0, 2.0, 2.0)


def _run_python(code: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        cwd=Path(__file__).resolve().parent,
        timeout=300,
        check=False,
    )


def test_importing_the_module_does_not_load_kit_or_usd():
    result = _run_python(
        """
        import sys
        from imitationlab.runners import launch_compat

        loaded = [m for m in sys.modules if m.split(".")[0] in ("isaacsim", "carb")]
        loaded += [m for m in sys.modules if m.startswith("omni.kit")]
        assert not loaded, loaded
        # A pxr import before Kit starts breaks the Kit USD extensions. The
        # Isaac Lab task registration imports pxr, so it must stay out.
        early = [
            name for name in ("pxr", "isaaclab_imitation", "imitationlab.envs.isaaclab.tasks")
            if name in sys.modules
        ]
        assert not early, early
        print("import ok")
        """
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert "import ok" in result.stdout


def test_attach_video_recorder_can_path_trace(tmp_path):
    import isaaclab_visualizers.newton as newton_viz

    cfg = _video_cfg(num_envs=1)
    launch_compat.attach_video_recorder(
        cfg, output_dir=tmp_path, video_length=10, video_interval=0, renderer="rtx"
    )
    (recorder,) = cfg.video_recorders
    assert recorder.source == "visualizer:newton_rtx"
    visualizer = cfg.sim.visualizer_cfgs[-1]
    if hasattr(newton_viz, "NewtonRTXBackendCfg"):
        assert visualizer.backend.visualizer_type == "newton_rtx"
        settings = visualizer.backend.render_settings
    else:
        assert visualizer.backend.visualizer_type == "newton"
        assert visualizer.backend.initial_renderer == "rtx"
        settings = visualizer.backend.rtx_render_settings
    assert visualizer.headless
    assert settings["omni:rtx:pt:denoising:enabled"] == ("Bool", True)
    with pytest.raises(ValueError, match="renderer"):
        launch_compat.attach_video_recorder(
            cfg, output_dir=tmp_path, video_length=10, video_interval=0, renderer="x"
        )


def test_headless_visualizer_cfg_splits_view_and_backend_fields():
    from isaaclab_visualizers.newton import NewtonGLBackendCfg

    visualizer = launch_compat.headless_visualizer_cfg(
        "gl",
        window_width=640,
        window_height=480,
        eye=(1.0, 2.0, 3.0),
        show_collision=True,
        streaming_view=False,
        headless=False,
    )
    assert visualizer.backend.visualizer_type == NewtonGLBackendCfg().visualizer_type
    assert tuple(visualizer.window.size) == (640, 480)
    assert visualizer.eye == (1.0, 2.0, 3.0)
    assert visualizer.headless is True
    assert visualizer.streaming_view is False
    assert visualizer.backend.show_collision is True
    with pytest.raises(ValueError, match="renderer"):
        launch_compat.headless_visualizer_cfg("x")


def test_headless_visualizer_cfg_refuses_unknown_fields():
    for field in ("rtx_environment", "update_frequency", "no_such_field"):
        with pytest.raises(TypeError, match=field):
            launch_compat.headless_visualizer_cfg("rtx", **{field: 1})


def test_attach_video_recorder_keeps_the_other_backends_of_a_declaration(tmp_path):
    """A declaration may list several backends or none (settings only)."""
    from isaaclab.visualizers.visualizer_cfg import VisualizerCfg
    from isaaclab_visualizers.newton import NewtonGLBackendCfg
    from isaaclab_visualizers.rerun import RerunBackendCfg

    both = VisualizerCfg(
        backend=[NewtonGLBackendCfg(), RerunBackendCfg()], eye=(5.0, 5.0, 5.0)
    )
    settings_only = VisualizerCfg(eye=(6.0, 6.0, 6.0))
    gl_only = VisualizerCfg(backend=NewtonGLBackendCfg())
    cfg = _video_cfg(num_envs=4)
    cfg.sim.visualizer_cfgs = [both, settings_only, gl_only]
    launch_compat.attach_video_recorder(
        cfg, output_dir=tmp_path, video_length=10, video_interval=0
    )
    rerun_only, kept_settings, recorder_viz = cfg.sim.visualizer_cfgs
    assert [b.visualizer_type for b in rerun_only.backend] == ["rerun"]
    assert rerun_only.eye == (5.0, 5.0, 5.0)
    assert kept_settings is settings_only
    assert (
        recorder_viz.backend.visualizer_type == NewtonGLBackendCfg().visualizer_type
        and recorder_viz.headless
    )
