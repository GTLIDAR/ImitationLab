"""Architectural boundary tests for ``imitationlab.algorithms``."""

from __future__ import annotations

import ast
from pathlib import Path

from imitationlab.algorithms import MBRL, DiffSR, SuperMimic, SVG
from imitationlab.algorithms.common.model_based.learner import ModelBasedLearner

ALGO_ROOT = Path(__file__).resolve().parents[1]
COMMON_ROOT = ALGO_ROOT / "common"

CONCRETE_LEARNERS = ("diffsr", "ppo", "supermimic", "svg")
SIMULATOR_PREFIXES = (
    "isaaclab",
    "omni",
    "pxr",
    "newton",
    "mujoco",
    "imitationlab.envs",
)


def _iter_imports(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    modules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.append(node.module)
    return modules


def test_common_algorithms_do_not_import_concrete_learners() -> None:
    """``algorithms/common`` must never depend on sibling learner packages."""
    violations: list[str] = []
    for py_file in sorted(COMMON_ROOT.rglob("*.py")):
        rel = py_file.relative_to(ALGO_ROOT)
        for mod in _iter_imports(py_file):
            for sibling in CONCRETE_LEARNERS:
                prefix = f"imitationlab.algorithms.{sibling}"
                if mod == prefix or mod.startswith(f"{prefix}."):
                    violations.append(f"{rel}: imports {mod}")
    assert not violations, "Inverted imports found:\n" + "\n".join(violations)


def test_algorithms_remain_simulator_independent() -> None:
    """Non-test algorithm modules must not directly import simulator packages."""
    violations: list[str] = []
    for py_file in sorted(ALGO_ROOT.rglob("*.py")):
        if "tests" in py_file.relative_to(ALGO_ROOT).parts:
            continue
        rel = py_file.relative_to(ALGO_ROOT)
        for mod in _iter_imports(py_file):
            for sim in SIMULATOR_PREFIXES:
                if mod == sim or mod.startswith(f"{sim}."):
                    violations.append(f"{rel}: imports {mod}")
    assert not violations, "Simulator imports found in algorithms:\n" + "\n".join(
        violations
    )


def test_model_based_learner_hierarchy_and_mro() -> None:
    """Concrete model-based learners inherit cleanly from ModelBasedLearner."""
    for cls in (SuperMimic, SVG, DiffSR, MBRL):
        assert issubclass(cls, ModelBasedLearner)
    assert issubclass(DiffSR, SuperMimic)
    assert issubclass(MBRL, DiffSR)
    assert issubclass(MBRL, SVG)
    assert issubclass(MBRL, SuperMimic)
