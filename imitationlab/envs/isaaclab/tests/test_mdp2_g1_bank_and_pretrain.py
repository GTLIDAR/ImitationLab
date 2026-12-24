"""CPU tests of the G1 data-only reference bank and macro-transition sampler."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from imitationlab.data_tools.reference_arrays.schema import FORMAT_VERSION, SIDECAR_NAME
from imitationlab.envs.isaaclab.task_model.g1_kinematics import (
    G1_ISAACLAB_JOINT_NAMES,
    G1_TRACKED_BODY_NAMES,
)
from imitationlab.envs.isaaclab.task_model.quat import quat_mul
from imitationlab.envs.isaaclab.tasks.mdp2.g1.bank import (
    load_g1_bank_data,
    load_g1_reference_library,
    resolve_excluded_ranks,
)
from imitationlab.envs.isaaclab.tasks.mdp2.g1.macro_sampler import (
    StandaloneG1MacroSampler,
    supports_standalone_sampling,
)

FRAMES = (40, 30, 25)
NAMES = ("walk", "turn", "dance")
QPOS_TERMS = ["expert_motion_qpos", "expert_anchor_pos_b", "expert_anchor_ori_b"]


def _qpos(frames: int, clip: int) -> np.ndarray:
    t = np.arange(frames, dtype=np.float32)
    rows = np.zeros((frames, 36), np.float32)
    rows[:, 0] = 0.02 * t + clip
    rows[:, 1] = -0.01 * t
    rows[:, 2] = 0.78
    yaw = 0.03 * t + 0.4 * clip
    rows[:, 3] = np.cos(yaw / 2)
    rows[:, 6] = np.sin(yaw / 2)
    # Frame, clip and joint are all recoverable from a value.
    rows[:, 7:] = 0.001 * t[:, None] + 0.1 * clip + 0.002 * np.arange(29)
    return rows


def _write_manifest(root: Path, entries: list[dict]) -> Path:
    path = root / "manifest.json"
    path.write_text(json.dumps({"dataset": {"trajectories": {"lafan1_csv": entries}}}))
    return path


@pytest.fixture
def manifest(tmp_path: Path) -> Path:
    entries = []
    order = np.arange(29)[::-1]
    for clip, (name, frames) in enumerate(zip(NAMES, FRAMES)):
        rows = _qpos(frames, clip)
        arrays = {"fps": np.array([50])}
        entry = {"name": name, "path": f"{name}.npz", "input_fps": 50}
        if name == "turn":
            # Joint columns stored in reverse order, and a cropped range.
            rows = np.concatenate((rows[:, :7], rows[:, 7:][:, order]), axis=1)
            arrays["joint_names"] = np.array(G1_ISAACLAB_JOINT_NAMES)[order]
            entry["frame_range"] = [3, 22]
        np.savez(tmp_path / f"{name}.npz", qpos=rows, **arrays)
        entries.append(entry)
    return _write_manifest(tmp_path, entries)


@pytest.fixture
def arrays_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "arrays"
    directory.mkdir()
    # A packed trajectory already holds T - 1 rows.
    clips = [_qpos(frames, clip)[:-1] for clip, frames in enumerate(FRAMES)]
    qpos = np.concatenate(clips)
    qvel = np.ones((len(qpos), 35), np.float32)
    specs = {}
    for name, array in (("qpos", qpos), ("qvel", qvel)):
        array.tofile(directory / f"{name}.memmap")
        specs[name] = {"shape": list(array.shape), "dtype": "float32"}
    ends = np.cumsum([len(clip) for clip in clips]).tolist()
    sidecar = {
        "format_version": FORMAT_VERSION,
        "key": {
            "arrays": specs,
            "body_names": list(G1_TRACKED_BODY_NAMES),
            "joint_names": list(G1_ISAACLAB_JOINT_NAMES),
            "anchor_body": "pelvis",
            "source": {"persist_id": "synthetic-v1"},
        },
        "traj_info": {
            "written": len(qpos),
            "start_index": [0, *ends[:-1]],
            "end_index": ends,
            "ordered_traj_list": [["lafan1", n, "trajectory_0"] for n in NAMES],
        },
    }
    (directory / SIDECAR_NAME).write_text(json.dumps(sidecar))
    return directory


def _env_cfg(manifest=None, arrays=None, **overrides) -> SimpleNamespace:
    data = SimpleNamespace(
        manifest=None if manifest is None else str(manifest),
        reference_arrays_dir=None if arrays is None else str(arrays),
        cache_dir=None,
        persist_dir=None,
        persist_id=None,
        clips=None,
        takes=None,
        storage_device="cpu",
        macro_cache_device=None,
    )
    reference = SimpleNamespace(
        anchor_body_name="pelvis",
        ee_body_names=["left_ankle_roll_link", "right_wrist_yaw_link"],
        keypoint_body_names=["torso_link"],
        selection=SimpleNamespace(custom_fn=None),
    )
    fields = {
        "sim": SimpleNamespace(device="cpu"),
        "data": data,
        "command_interface": SimpleNamespace(reference=reference),
        "reference_body_names": list(G1_TRACKED_BODY_NAMES),
        "expert_macro_state_terms": list(QPOS_TERMS),
        "expert_macro_frame_stride": 1,
        "expert_macro_anchor_mode": "robot",
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


def test_manifest_bank(manifest: Path) -> None:
    bank = load_g1_bank_data(manifest=manifest)
    assert bank.motion_names == NAMES
    # frame_range [3, 22] keeps 20 frames; every clip then drops its last one.
    assert bank.lengths.tolist() == [39, 19, 24]
    assert bank.starts.tolist() == [0, 39, 58]
    assert bank.qpos.shape == (82, 36)
    np.testing.assert_allclose(bank.qpos[39:58], _qpos(30, 1)[2:21], atol=1e-6)

    loaded = load_g1_reference_library(manifest=manifest)
    assert loaded.source_kind == "manifest" and loaded.store is None
    assert loaded.library.states.shape == (82, 71)
    assert loaded.library.length.tolist() == [39, 19, 24]


def test_clip_subset_sets_rank_order(manifest: Path) -> None:
    bank = load_g1_bank_data(manifest=manifest, clips=["dance", "walk"])
    assert bank.motion_names == ("dance", "walk")
    assert bank.lengths.tolist() == [24, 39]
    np.testing.assert_allclose(bank.qpos[:24], _qpos(25, 2)[:-1], atol=1e-6)
    with pytest.raises(ValueError, match="does not declare"):
        load_g1_bank_data(manifest=manifest, clips=["run"])


@pytest.mark.parametrize(
    ("fps", "scale", "match"), [(30, 1.0, "50 Hz"), (50, 1.5, "unit length")]
)
def test_manifest_rejects_bad_clips(tmp_path, fps, scale, match) -> None:
    rows = _qpos(10, 0)
    rows[:, 3:7] *= scale
    np.savez(tmp_path / "bad.npz", qpos=rows, fps=np.array([fps]))
    path = _write_manifest(
        tmp_path, [{"name": "bad", "path": "bad.npz", "input_fps": 50}]
    )
    with pytest.raises(ValueError, match=match):
        load_g1_bank_data(manifest=path)


def test_packed_bank(arrays_dir: Path, tmp_path: Path) -> None:
    loaded = load_g1_reference_library(reference_arrays_dir=arrays_dir)
    assert loaded.source_kind == "reference_arrays"
    assert loaded.persist_id == "synthetic-v1"
    assert loaded.motion_names == NAMES
    assert loaded.library.length.tolist() == [39, 29, 24]
    assert loaded.library.start.tolist() == [0, 39, 68]
    assert loaded.library.states.shape == (92, 71)

    subset = load_g1_reference_library(
        reference_arrays_dir=arrays_dir, clips=["dance", "walk"]
    )
    assert subset.library.start.tolist() == [0, 24]
    torch.testing.assert_close(subset.library.states[:24], loaded.library.states[68:92])
    torch.testing.assert_close(subset.library.states[24:], loaded.library.states[:39])

    names = tmp_path / "exclude.txt"
    names.write_text("# comment\ndance  # trailing\n\nwalk\ndance\n")
    assert resolve_excluded_ranks(loaded.motion_names, names) == [0, 2]
    assert resolve_excluded_ranks(loaded.motion_names, "") == []
    names.write_text("run\n")
    with pytest.raises(ValueError, match="not in the bank"):
        resolve_excluded_ranks(loaded.motion_names, names)
    with pytest.raises(RuntimeError, match="persist_id"):
        load_g1_bank_data(reference_arrays_dir=arrays_dir, persist_id="other")


def test_resolve_excluded_ranks_wheel_recipe_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from imitationlab.envs.isaaclab.tasks.mdp2.g1 import bank as g1_bank

    installed = tmp_path / "prefix" / "share" / "imitationlab" / "recipes"
    exclude_file = installed / "g1" / "bones_seed_union_exclude.txt"
    exclude_file.parent.mkdir(parents=True)
    exclude_file.write_text("# installed wheel recipe mask\ndance\nwalk\n")

    monkeypatch.setattr(g1_bank, "_REPOSITORY_ROOT", tmp_path / "site_packages")
    monkeypatch.setattr(g1_bank, "recipes_root", lambda: installed)
    assert resolve_excluded_ranks(
        NAMES, "experiments/recipes/g1/bones_seed_union_exclude.txt"
    ) == [0, 2]
    with pytest.raises(FileNotFoundError):
        resolve_excluded_ranks(NAMES, "experiments/recipes/g1/missing_mask.txt")


@pytest.mark.parametrize("source", ["manifest", "arrays"])
def test_macro_batch_contract(source, manifest, arrays_dir) -> None:
    cfg = _env_cfg(**{source: manifest if source == "manifest" else arrays_dir})
    assert supports_standalone_sampling(cfg)
    sampler = StandaloneG1MacroSampler(cfg)
    assert sampler.expert_trajectory_motion_names() == list(NAMES)
    assert sampler.expert_macro_feature_slices(horizon_steps=10) == {
        "expert_motion_qpos": (0, 29),
        "expert_anchor_pos_b": (29, 32),
        "expert_anchor_ori_b": (32, 38),
    }
    torch.manual_seed(0)
    hl = sampler.sample_expert_macro_transition_batch(64, 10, split="all")["hl"]
    assert hl["state"].shape == (64, 38)
    assert hl["future_window"].shape == (64, 10, 38)
    torch.testing.assert_close(hl["target"], hl["future_window"][:, -1])
    assert hl.get("state_history") is None

    bank = sampler.bank
    end = bank.starts[hl["traj_rank"]] + bank.lengths[hl["traj_rank"]] - 1
    start = bank.starts[hl["traj_rank"]] + hl["local_step"]
    torch.testing.assert_close(hl["state"][:, :29], bank.qpos[start, 7:])
    target = torch.minimum(start + 10, end)
    torch.testing.assert_close(hl["target"][:, :29], bank.qpos[target, 7:])
    # The window is anchored on its own current pose.
    torch.testing.assert_close(hl["state"][:, 29:32], torch.zeros(64, 3))
    identity = torch.tensor([1.0, 0.0, 0.0, 1.0, 0.0, 0.0])
    torch.testing.assert_close(hl["state"][:, 32:], identity.expand(64, 6))


def test_history_stride_and_splits(manifest: Path) -> None:
    sampler = StandaloneG1MacroSampler(_env_cfg(manifest, expert_macro_frame_stride=3))
    hl = sampler.sample_expert_macro_transition_batch(
        32, 4, trajectory_ranks=[0], state_history_steps=2
    )["hl"]
    assert hl["state_history"].shape == (32, 3, 38)
    step = (hl["local_step"] + 3).clamp(max=38)
    torch.testing.assert_close(
        hl["future_window"][:, 0, :29], sampler.bank.qpos[step, 7:]
    )

    def ranks(split: str) -> set[int]:
        batch = sampler.sample_expert_macro_transition_batch(
            256, 4, split=split, eval_fraction=0.34, split_seed=7
        )
        return set(batch["hl", "traj_rank"].tolist())

    train, held_out = ranks("train"), ranks("eval")
    assert len(held_out) == 1 and train | held_out == {0, 1, 2}
    assert not train & held_out


def test_heading_frame_keeps_height(manifest: Path) -> None:
    sampler = StandaloneG1MacroSampler(
        _env_cfg(manifest, expert_macro_anchor_mode="expert_heading")
    )
    hl = sampler.sample_expert_macro_transition_batch(16, 5, trajectory_ranks=[0])["hl"]
    torch.testing.assert_close(hl["state"][:, 29:31], torch.zeros(16, 2))
    torch.testing.assert_close(hl["state"][:, 31], torch.full((16,), 0.78))
    # Clip 0 turns 0.03 rad per frame.
    inside = hl["local_step"] + 5 <= 38
    heading = torch.atan2(hl["target"][:, 34], hl["target"][:, 32])
    torch.testing.assert_close(heading[inside], torch.full_like(heading[inside], 0.15))


def test_body_velocity_and_library_terms(manifest: Path, arrays_dir: Path) -> None:
    terms = ["expert_motion", "expert_anchor_pos_b", "expert_anchor_ori_b"]
    cfg = _env_cfg(
        arrays=arrays_dir,
        expert_macro_state_terms=[*terms, "expert_ee_pos_b"],
    )
    sampler = StandaloneG1MacroSampler(cfg)
    hl = sampler.sample_expert_macro_transition_batch(8, 3)["hl"]
    # No stored body states, so the end effectors come from forward kinematics.
    assert hl["state"].shape == (8, 58 + 3 + 6 + 6)
    torch.testing.assert_close(hl["state"][:, 29:58], torch.ones(8, 29))
    assert torch.isfinite(hl["state"]).all()

    cfg = _env_cfg(manifest, expert_macro_anchor_mode="reference_heading")
    cfg.expert_macro_state_terms = [
        "expert_motion",
        "expert_root_lin_vel_b",
        "expert_root_ang_vel_b",
        "expert_anchor_pos_b",
        "expert_anchor_ori_b",
    ]
    hl = StandaloneG1MacroSampler(cfg).sample_expert_macro_transition_batch(8, 3)["hl"]
    assert hl["state"].shape == (8, 73)
    # Yaw rate of every clip is 0.03 rad per 20 ms.
    torch.testing.assert_close(hl["state"][:, 63], torch.full((8,), 1.5))
    assert math.isclose(float(hl["state"][:, 66].abs().max()), 0.0, abs_tol=1e-6)


def test_custom_selector_needs_the_environment(manifest: Path) -> None:
    cfg = _env_cfg(manifest)
    cfg.command_interface.reference.selection.custom_fn = lambda ids, n: ids % n
    assert not supports_standalone_sampling(cfg)
    cfg = _env_cfg(manifest)
    cfg.data.cache_dir = "cache"
    assert not supports_standalone_sampling(cfg)


def test_offline_trainer_runs_on_the_sampler(manifest: Path) -> None:
    from imitationlab.encoders.diffsr.pretrain import (
        HighLevelSkillDiffSRConfig,
        HighLevelSkillDiffSRTrainer,
    )

    config = HighLevelSkillDiffSRConfig(
        horizon_steps=5,
        z_dim=8,
        encoder_hidden_dims=(32,),
        diffsr_feature_dim=8,
        diffsr_embed_dim=16,
        diffsr_f_hidden_dims=(32,),
        diffsr_g_hidden_dims=(32,),
        diffsr_mu_hidden_dims=(32,),
        batch_size=16,
        num_updates=2,
        log_interval=1,
        eval_batches=1,
        device="auto",
    )
    trainer = HighLevelSkillDiffSRTrainer(
        config=config, env=StandaloneG1MacroSampler(_env_cfg(manifest))
    )
    assert trainer.state_dim == 38 and trainer.device.type == "cpu"
    assert trainer.feature_slices["expert_anchor_ori_b"] == (32, 38)
    trainer.train()
    assert trainer.update == 2


def test_reference_heading_equals_the_library_goal(manifest: Path) -> None:
    """The frames after the current one are the tracker's explicit goal."""
    cfg = _env_cfg(
        manifest,
        expert_macro_anchor_mode="reference_heading",
        expert_macro_state_terms=[
            "expert_anchor_pos_b",
            "expert_anchor_ori_b",
            "expert_root_lin_vel_b",
            "expert_root_ang_vel_b",
            "expert_motion",
        ],
    )
    sampler = StandaloneG1MacroSampler(cfg)
    hl = sampler.sample_expert_macro_transition_batch(64, 6)["hl"]
    library = load_g1_reference_library(manifest=manifest).library
    goal = library.goal(hl["traj_rank"], hl["local_step"], 6).reshape(64, 6, 73)
    # The goal scales joint velocity and zeroes velocities past a clip's end.
    goal = torch.cat((goal[..., :44], goal[..., 44:] * 10), -1)
    inside = hl["local_step"] + 6 < library.length[hl["traj_rank"]]
    assert inside.sum() > 16
    torch.testing.assert_close(hl["future_window"][inside], goal[inside])


def _rotate(quat: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    pure = torch.cat((torch.zeros_like(vector[..., :1]), vector), -1)
    return quat_mul(quat_mul(quat, pure), _conjugate(quat))[..., 1:]


def _conjugate(quat: torch.Tensor) -> torch.Tensor:
    return quat * quat.new_tensor([1.0, -1.0, -1.0, -1.0])


def _rot6d(quat: torch.Tensor) -> torch.Tensor:
    axes = torch.eye(3)
    columns = [_rotate(quat, axes[i].expand(*quat.shape[:-1], 3)) for i in (0, 1)]
    return torch.stack(columns, -1).flatten(-2)


@pytest.mark.parametrize("mode", ["robot", "expert_heading", "robot_pos_heading"])
def test_anchor_frames_of_stored_bodies(tmp_path: Path, mode: str) -> None:
    """Every pose is checked against quaternion algebra on the stored states."""
    generator = torch.Generator().manual_seed(1)
    frames, bodies = 20, ["pelvis", "left_ankle_roll_link", "right_wrist_yaw_link"]
    pos = torch.randn(frames, 3, 3, generator=generator)
    quat = torch.nn.functional.normalize(
        torch.randn(frames, 3, 4, generator=generator), dim=-1
    )
    qpos = _qpos(frames, 0)
    np.savez(
        tmp_path / "tilted.npz",
        qpos=qpos,
        fps=np.array([50]),
        body_names=np.array(bodies),
        body_pos_w=pos.numpy(),
        body_quat_w=quat.numpy(),
    )
    path = _write_manifest(
        tmp_path, [{"name": "tilted", "path": "tilted.npz", "input_fps": 50}]
    )
    cfg = _env_cfg(
        path,
        expert_macro_anchor_mode=mode,
        expert_macro_state_terms=[*QPOS_TERMS, "expert_ee_pos_b", "expert_ee_ori_b"],
    )
    cfg.command_interface.reference.ee_body_names = bodies[1:]
    sampler = StandaloneG1MacroSampler(cfg)
    hl = sampler.sample_expert_macro_transition_batch(16, 4)["hl"]

    now = hl["local_step"]
    later = (now + 4).clamp(max=frames - 2)
    origin, anchor = pos[now, 0].clone(), quat[now, 0].clone()
    if mode != "robot":
        origin[:, 2] = 0
        anchor[:, 1:3] = 0
        anchor = torch.nn.functional.normalize(anchor, dim=-1)
    inverse = _conjugate(anchor)[:, None]
    local_pos = _rotate(inverse.expand(-1, 3, -1), pos[later] - origin[:, None])
    local_rot = _rot6d(quat_mul(inverse.expand(-1, 3, -1), quat[later]))
    expected = torch.cat(
        (
            torch.from_numpy(qpos)[later, 7:],
            local_pos[:, 0],
            local_rot[:, 0],
            local_pos[:, 1:].flatten(1),
            local_rot[:, 1:].flatten(1),
        ),
        -1,
    )
    torch.testing.assert_close(hl["target"], expected)


def test_end_effectors_without_stored_bodies_match_library_fk(arrays_dir) -> None:
    cfg = _env_cfg(
        arrays=arrays_dir,
        expert_macro_state_terms=["expert_anchor_pos_b", "expert_ee_pos_b"],
    )
    sampler = StandaloneG1MacroSampler(cfg)
    hl = sampler.sample_expert_macro_transition_batch(16, 3)["hl"]
    library = load_g1_reference_library(reference_arrays_dir=arrays_dir).library
    ref = library.gather(hl["traj_rank"], hl["local_step"])
    ee = library.body_index(cfg.command_interface.reference.ee_body_names)
    offset = ref.body_pos[:, ee] - ref.root_pos[:, None]
    expected = (ref.root_rot.mT[:, None] @ offset[..., None]).flatten(1)
    torch.testing.assert_close(hl["state"][:, 3:], expected)


def test_split_is_the_seeded_permutation(manifest: Path) -> None:
    sampler = StandaloneG1MacroSampler(_env_cfg(manifest))
    order = torch.randperm(3, generator=torch.Generator().manual_seed(7))
    for split, expected in (("eval", order[:1]), ("train", order[1:])):
        batch = sampler.sample_expert_macro_transition_batch(
            256, 2, split=split, eval_fraction=0.34, split_seed=7
        )
        assert set(batch["hl", "traj_rank"].tolist()) == set(expected.tolist())


def test_sampling_needs_no_simulator_or_environment_code(manifest: Path) -> None:
    program = f"""
import sys, types
from pathlib import Path

BLOCKED = (
    "imitationlab.envs.isaaclab.envs.expert_data_plane",
    "imitationlab.envs.isaaclab.envs.imitation_rl_env",
    "imitationlab.envs.isaaclab.tasks.manager_based",
)

class Block:
    def find_spec(self, name, path=None, target=None):
        if name.startswith(BLOCKED):
            raise ImportError("blocked: " + name)

sys.meta_path.insert(0, Block())
# The task packages register simulator tasks on import; stand in bare packages.
import imitationlab.envs.isaaclab as isaaclab_envs
for name in ("tasks", "tasks.mdp2", "tasks.mdp2.g1"):
    package = types.ModuleType("imitationlab.envs.isaaclab." + name)
    package.__path__ = [str(Path(isaaclab_envs.__path__[0], *name.split(".")))]
    sys.modules[package.__name__] = package

from imitationlab.envs.isaaclab.tasks.mdp2.g1.macro_sampler import (
    StandaloneG1MacroSampler,
)
from types import SimpleNamespace as S
reference = S(anchor_body_name="pelvis", ee_body_names=[], keypoint_body_names=[])
cfg = S(
    sim=S(device="cpu"),
    data=S(
        manifest={str(manifest)!r},
        reference_arrays_dir=None,
        clips=None,
        takes=None,
    ),
    command_interface=S(reference=reference),
    expert_macro_state_terms={QPOS_TERMS!r},
)
StandaloneG1MacroSampler(cfg).sample_expert_macro_transition_batch(4, 3)
loaded = {{name.split(".")[0] for name in sys.modules}}
loaded &= {{"isaaclab", "isaacsim", "omni", "carb", "newton"}}
assert not loaded, loaded
"""
    subprocess.run([sys.executable, "-c", program], check=True, timeout=300)
