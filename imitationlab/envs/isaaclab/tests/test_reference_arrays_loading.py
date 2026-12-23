"""Opening prebuilt reference arrays: what is served and what is refused."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from imitationlab.data_tools.reference_arrays.build import build_reference_arrays
from imitationlab.envs.isaaclab.envs.reference_arrays import (
    ReferenceArrayStore,
)
from imitationlab.envs.isaaclab.tasks.manager_based.imitation.motion_data import (
    MotionDataCfg,
)


SOURCE_BODY_NAMES = ("pelvis", "spare_link", "torso_link", "left_knee_link")
TRACKED = ["pelvis", "torso_link", "left_knee_link"]
ANCHOR = "torso_link"
PERSIST_ID = "synthetic@feedface"
LENGTHS = {"walk": 9, "wave": 6}
NUM_JOINTS = 5


def _write_tree(tmp_path: Path) -> Path:
    npz_dir = tmp_path / "npz"
    npz_dir.mkdir(parents=True)
    entries = []
    for index, (name, frames) in enumerate(LENGTHS.items()):
        rng = np.random.default_rng(index)
        bodies = len(SOURCE_BODY_NAMES)
        np.savez(
            npz_dir / f"{name}.npz",
            qpos=rng.standard_normal((frames, 7 + NUM_JOINTS), dtype=np.float32),
            qvel=rng.standard_normal((frames, 6 + NUM_JOINTS), dtype=np.float32),
            body_pos_w=rng.standard_normal((frames, bodies, 3), dtype=np.float32),
            body_quat_w=rng.standard_normal((frames, bodies, 4), dtype=np.float32),
            body_lin_vel_w=rng.standard_normal((frames, bodies, 3), dtype=np.float32),
            body_ang_vel_w=rng.standard_normal((frames, bodies, 3), dtype=np.float32),
            joint_names=np.asarray([f"j{i}" for i in range(NUM_JOINTS)]),
            body_names=np.asarray(SOURCE_BODY_NAMES),
        )
        entries.append({"name": name, "path": f"npz/{name}.npz", "input_fps": 50.0})

    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps({"dataset": {"trajectories": {"lafan1_csv": entries}}}),
        encoding="utf-8",
    )
    return manifest


@pytest.fixture
def built(tmp_path: Path) -> tuple[Path, Path]:
    manifest = _write_tree(tmp_path)
    output_dir = tmp_path / "arrays"
    build_reference_arrays(
        manifest=manifest,
        output_dir=output_dir,
        persist_id=PERSIST_ID,
        body_names=list(TRACKED),
        anchor_body=ANCHOR,
        workers=1,
    )
    return manifest, output_dir


def test_a_different_anchor_inside_the_body_set_is_derived_not_refused(
    built,
) -> None:
    """A published artifact must serve every anchor it retains.

    The anchor pose is also in body_pos_w/body_quat_w, so baking one anchor
    must not force a second 49.4 GB upload for the other anchor in use.
    """
    _manifest, output_dir = built
    other = "pelvis"  # built with ANCHOR == "torso_link"
    assert other in TRACKED and other != ANCHOR

    store = ReferenceArrayStore.open(
        output_dir, body_names=list(TRACKED), anchor_body=other
    )
    assert store.anchor_source(other) == TRACKED.index(other)
    assert store.anchor_source(ANCHOR) is None


def test_an_anchor_outside_the_body_set_is_still_refused(built) -> None:
    _manifest, output_dir = built
    with pytest.raises(RuntimeError, match="cannot serve an environment anchored"):
        ReferenceArrayStore.open(
            output_dir, body_names=list(TRACKED), anchor_body="spare_link"
        )


def test_a_directory_built_for_other_content_is_refused(built) -> None:
    _manifest, output_dir = built

    with pytest.raises(RuntimeError, match="column positions"):
        ReferenceArrayStore.open(
            output_dir, body_names=["pelvis", "torso_link"], anchor_body=ANCHOR
        )
    with pytest.raises(RuntimeError, match="env.data.persist_id"):
        ReferenceArrayStore.open(
            output_dir,
            body_names=list(TRACKED),
            anchor_body=ANCHOR,
            persist_id="something-else@0000",
        )
    # Body order is a column mapping, so a permutation is a different artifact.
    with pytest.raises(RuntimeError, match="column positions"):
        ReferenceArrayStore.open(
            output_dir, body_names=list(reversed(TRACKED)), anchor_body=ANCHOR
        )


def test_an_interrupted_build_is_not_loadable(built, tmp_path: Path) -> None:
    _manifest, output_dir = built
    (output_dir / "reference_arrays_manifest.json").unlink()
    with pytest.raises(FileNotFoundError, match="quarantine"):
        ReferenceArrayStore.open(
            output_dir, body_names=list(TRACKED), anchor_body=ANCHOR
        )


def _resolve(**kwargs):
    return MotionDataCfg(**kwargs).resolve(
        sim_dt=0.005, decimation=4, joint_names=[], canonical_joint_names=[]
    )


def test_reference_arrays_win_over_a_cache_dir_but_never_over_a_manifest(
    tmp_path: Path,
) -> None:
    """A task default that names a manifest must not silently win.

    Resolution would otherwise take the Zarr branch and ignore the arrays, which
    reads like a slow run rather than a misconfiguration.
    """
    resolved = _resolve(reference_arrays_dir=str(tmp_path), cache_dir=str(tmp_path))
    assert resolved is not None
    assert resolved.reference_arrays_dir == str(tmp_path.resolve())
    assert resolved.can_build is False

    with pytest.raises(ValueError, match="env.data.manifest=null"):
        _resolve(reference_arrays_dir=str(tmp_path), manifest="/some/manifest.json")

    # And with nothing declared at all, resolution still says "no data".
    assert _resolve() is None


def test_reference_prefetch_mode_is_validated_without_mutating_config() -> None:
    cfg = MotionDataCfg(reference_prefetch_mode="next-and-reset")
    assert cfg.resolved_reference_prefetch_mode() == "next_and_reset"
    assert cfg.reference_prefetch_mode == "next-and-reset"
    assert _resolve(reference_prefetch_mode="next") is None
    with pytest.raises(ValueError, match="reference_prefetch_mode"):
        _resolve(reference_prefetch_mode="many_frames")
    with pytest.raises(ValueError, match="reset_pool_size"):
        _resolve(reference_prefetch_reset_pool_size=0)


def test_a_truncated_array_is_caught_before_training(built) -> None:
    _manifest, output_dir = built
    path = output_dir / "body_quat_w.memmap"
    with path.open("r+b") as handle:
        handle.truncate(path.stat().st_size - 4)
    with pytest.raises(RuntimeError, match="bytes but its sidecar declares"):
        ReferenceArrayStore.open(
            output_dir, body_names=list(TRACKED), anchor_body=ANCHOR
        )
