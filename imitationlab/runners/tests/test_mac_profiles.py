import shlex

import pytest

from imitationlab.runners import launch
from imitationlab.runners.steel_metal import profiles
from imitationlab.runners.steel_metal.cli import argument_parser
from imitationlab.runners.steel_metal.config import (
    apply_overrides,
    build_config,
    configure_runtime,
    split_overrides,
)


@pytest.mark.parametrize(
    "device,ram,name",
    [
        ("mps", 19, "small"),
        ("mps", 20, "m6-24gb"),
        ("cpu", 32, "small"),
    ],
)
def test_auto_selection(monkeypatch, device, ram, name):
    monkeypatch.setattr(profiles, "detect_mac_memory_gib", lambda: ram)
    assert profiles.resolve_mac_profile("auto", device) == name
    assert profiles.resolve_mac_profile("off", device) == "off"


def config(*options, weights=None, previous=None):
    parser = argument_parser()
    flags, overrides = split_overrides(
        ["train", "--data", "bank", "--output", "out", "--device", "mps", *options]
    )
    args = parser.parse_args(flags)
    args.policy = args.policy or "supermimic"
    args.interface = args.interface or "explicit"
    _, profile = configure_runtime(parser, args, previous or {}, overrides)
    cfg = build_config(args, 100, weights or {}, profile)
    apply_overrides(parser, cfg, args, overrides)
    return cfg, args


def test_profile_overrides():
    cfg, args = config(
        "--hardware",
        "m6-24gb",
        "--batch-size",
        "24",
        "--no-compile",
        "--num-envs",
        "64",
        "wm.wm_batch_size=7",
        "env.reset_fail_share=0.2",
    )
    assert (cfg.env.num_envs, cfg.wm.imagine_batch, cfg.wm.wm_batch_size) == (64, 24, 7)
    assert cfg.wm.horizon == 20 and cfg.wm.bf16 and not cfg.wm.compile
    assert args.reset_fail_share == 0.2


@pytest.mark.parametrize(
    "policy,interface",
    [("svg", "explicit"), ("supermimic", "fsq"), ("diffsr", "explicit")],
)
def test_profile_compatible_with_policy_and_interface(policy, interface):
    cfg, _ = config(
        "--hardware", "m6-24gb", "--policy", policy, "--interface", interface
    )
    if policy == "svg":
        assert not cfg.wm.actor_residual and not cfg.wm.overlap_env_step
    elif interface == "fsq":
        assert not cfg.wm.actor_residual and not cfg.wm.goal_table
    else:
        assert (cfg.wm.dynamics_model, cfg.wm.wm_opt, cfg.wm.wm_structured) == (
            "diffsr",
            "adam",
            False,
        )


def test_checkpoint_preserves_sizes():
    saved = dict(wm_batch_size=23, imagine_batch=19, horizon=5)
    cfg, _ = config(
        "--checkpoint", "saved.pt", "--hardware", "auto", weights={"wm_config": saved}
    )
    assert all(getattr(cfg.wm, k) == v for k, v in saved.items())


def test_mac_profile_forwarding(capsys):
    launch.main(
        [
            "--backend",
            "steel-metal",
            "--hardware",
            "m6-24gb",
            "--data",
            "bank",
            "--dry-run",
        ]
    )
    argv = shlex.split(capsys.readouterr().out)
    assert argv[argv.index("--hardware") + 1] == "m6-24gb"


def test_auto_uses_overridden_device_and_explicit_env_sizes():
    cfg, args = config("--hardware", "auto", "env.device=cpu")
    assert cfg.device == "cpu" and cfg.env.num_envs == 128 and not cfg.wm.compile
    cfg, args = config(
        "--hardware", "m6-24gb", "env.num_envs=4", "--contact-refresh-substeps", "1"
    )
    assert cfg.env.num_envs == 4 and args.contact_refresh_substeps == 1
    assert (cfg.wm.wm_batch_size, cfg.wm.imagine_batch, args.reset_fail_share) == (
        512,
        768,
        0.4,
    )


def test_resume_refuses_new_profile():
    with pytest.raises(SystemExit):
        config("--checkpoint", "saved.pt", "--hardware", "m6-24gb")
