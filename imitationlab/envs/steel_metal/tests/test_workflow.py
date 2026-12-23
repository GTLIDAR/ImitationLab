"""Small G1 training segments through deployment, including portable latent bundles."""

import json
import os

import numpy as np
import pytest
import torch

from imitationlab.cli import main
from imitationlab.encoders.diffsr.pretrain import HighLevelSkillDiffSRConfig
from imitationlab.encoders.skill_encoder import build_skill_encoder
from imitationlab.runners.artifacts import checkpoint_run_spec, resolve_checkpoint
from imitationlab.runners.launch import ENCODERS
from imitationlab.runners.steel_metal import main as steel_main

pytestmark = pytest.mark.skipif(
    not os.getenv("STEEL_METAL_LIB") or not torch.backends.mps.is_available(),
    reason="requires local SteelC and Metal",
)


@pytest.mark.parametrize("policy", ["supermimic", "diffsr", "svg"])
@pytest.mark.parametrize("interface", ["explicit", "spectral", "fsq"])
def test_train_resume_and_evaluate_exported_bundle(
    tmp_path, monkeypatch, policy, interface
):
    # Run the command selected by the public CLI within pytest's process.
    def dispatch(executable, command):
        assert command[:3] == [executable, "-m", "imitationlab.runners.steel_metal"]
        steel_main(command[3:])

    monkeypatch.setattr(os, "execv", dispatch)
    data = tmp_path / "bank"
    data.mkdir()
    rows = np.zeros((90, 36), dtype=np.float32)
    rows[:, 2], rows[:, 6] = 0.8, 1
    np.savetxt(data / "stand.csv", rows, delimiter=",")
    options = []
    if interface != "explicit":
        config = HighLevelSkillDiffSRConfig(
            horizon_steps=4,
            z_dim=8,
            encoder_hidden_dims=(16,),
            encoder_window_mode="intermediate",
            macro_anchor_mode="robot_heading",
            macro_frame_stride=1,
            source_anchor="current",
            latent_mode=ENCODERS[interface],
            sonic_fsq_levels=(4,) * 8,
        )
        net = build_skill_encoder(
            state_dim=38,
            window_steps=3,
            z_dim=8,
            hidden_dims=(16,),
            spec=config.latent_spec(),
            activation=config.encoder_activation,
            layer_norm=config.encoder_layer_norm,
        )
        path = tmp_path / "encoder.pt"
        torch.save(
            dict(config=config.to_dict(), skill_encoder_state_dict=net.state_dict()),
            path,
        )
        options = ["--encoder", str(path)]
    cache = ["--mapped-references", str(tmp_path / "cache")]
    common = ["--data", str(data), "--num-envs", "4", *cache]
    main(
        [
            "train",
            *common,
            "--hardware",
            "small",
            "--frames",
            "32",
            "--policy",
            policy,
            "--interface",
            interface,
            *options,
            "--output",
            str(tmp_path / "first"),
            "--horizon",
            "2",
            "--batch-size",
            "4",
            "--dynamics-batch-size",
            "8",
            "--imagine-batch",
            "6",
            "--checkpoint-seconds",
            "60",
            "120",
            "300",
            "600",
            "mbrl.dynamics_batch_size=7",
            "agent.mbrl.actor_hidden=[32,32]",
            "mbrl.critic_hidden=[32]",
            "mbrl.dynamics_hidden=[32,32]",
            "mbrl.min_replay_steps=12",
            "mbrl.dynamics_batches_per_iter=1",
            "mbrl.critic_epochs=1",
            "mbrl.diffsr_embed_dim=32",
            "mbrl.diffsr_feature_dim=8",
            "env.randomize_context=false",
            "env.reset_fail_share=0.42",
        ]
    )
    recipe = json.loads(next((tmp_path / "first").rglob("config.json")).read_text())
    assert (
        recipe["mbrl"]["dynamics_batch_size"],
        recipe["mbrl"]["imagine_batch"],
    ) == (7, 6)
    first = next((tmp_path / "first").rglob("model_step_*.pt"))
    main(
        [
            "train",
            *common,
            "--checkpoint",
            str(first),
            "--frames",
            "64",
            "--output",
            str(tmp_path / "resume"),
        ]
    )
    checkpoint = next((tmp_path / "resume").rglob("model_step_*.pt"))
    assert (
        torch.load(checkpoint, map_location="cpu", weights_only=False)[
            "cumulative_env_frames"
        ]
        >= 64
    )
    resumed = json.loads(next((tmp_path / "resume").rglob("run.json")).read_text())
    assert resumed["reset_fail_share"] == 0.42 and resumed["profile"] == "small"
    bundle = tmp_path / "bundle"
    main(["export", "--checkpoint", str(checkpoint), "--output", str(bundle)])
    if options:
        path.unlink()  # Deployment must resolve the bundled encoder.
    saved = checkpoint_run_spec(bundle)
    assert (saved["policy"], saved["interface"]) == (policy, interface)
    result = tmp_path / "report.json"
    main(
        [
            "evaluate",
            *common,
            "--steps",
            "3",
            "--output",
            str(result),
            "--checkpoint",
            str(resolve_checkpoint(bundle)),
        ]
    )
    report = json.loads(result.read_text())
    assert report["metadata"]["encoder"] == saved["encoder"]
    assert report["aggregate"]["valid_transition_count"] > 0


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        (["mbrl.horizn=4"], "Unknown config field"),
        (["mbrl.horizon=nonsense"], "mbrl.horizon"),
        (["--policy", "svg", "--overlap-env-step"], "recorded real windows"),
    ],
)
def test_invalid_recipe_options(tmp_path, capsys, overrides, error):
    rows = np.zeros((10, 36))
    rows[:, 6] = 1
    np.savetxt(tmp_path / "stand.csv", rows, delimiter=",")
    with pytest.raises(SystemExit) as exc:
        steel_main(
            ["train", "--data", str(tmp_path), "--output", str(tmp_path), *overrides]
        )
    assert exc.value.code == 2 and error in capsys.readouterr().err
