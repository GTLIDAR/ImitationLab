"""Scene, physics, rewards and terminations of motion tracking. Choose them here.

The formulas are in ``mdp/``. ``config/g1/g1_env_cfg.py`` completes the environment.
"""

from dataclasses import MISSING, replace

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass
from isaaclab_experimental import mdp2
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
from isaaclab_tasks.utils import PresetCfg


from .mdp import rewards, terminations

CONTROL_STEP_DT = 0.02


def g1_physics() -> NewtonCfg:
    """The solver settings that G1 checkpoints were trained with."""
    return NewtonCfg(
        solver_cfg=MJWarpSolverCfg(
            njmax=500,
            nconmax=128,
            cone="pyramidal",
            integrator="implicitfast",
            use_mujoco_contacts=True,
        ),
        num_substeps=4,
    )


@configclass
class G1PhysicsCfg(PresetCfg):
    """Both names select the one solver recipe that this task supports."""

    default = g1_physics()
    newton_mjwarp = g1_physics()


@configclass
class G1SceneCfg(InteractiveSceneCfg):
    """A flat plane, the robot and a dome light; no sensors."""

    ground = AssetBaseCfg(prim_path="/World/ground", spawn=sim_utils.GroundPlaneCfg())
    robot: ArticulationCfg = MISSING
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(intensity=750.0),
    )


@configclass
class G1TrackingRewards:
    """Follow the reference motion. Set a field to None to remove that reward.

    Imagined G1 rollouts reuse the configured stateless Torch formulas and
    parameters over the eight differentiable tracking errors.
    """

    body_pos: mdp2.Reward | None = mdp2.Reward(
        rewards.gaussian_tracking,
        inputs={"error_sq": mdp2.quantities.body_pos_error},
        params={"scale": 1.0, "std": 0.3},
        weight=1.0,
    )
    body_ori: mdp2.Reward | None = mdp2.Reward(
        rewards.gaussian_tracking,
        inputs={"error_sq": mdp2.quantities.body_ori_error},
        params={"scale": 1.0, "std": 0.4},
        weight=1.0,
    )
    body_lin_vel: mdp2.Reward | None = mdp2.Reward(
        rewards.gaussian_tracking,
        inputs={"error_sq": mdp2.quantities.body_lin_vel_error},
        params={"scale": 1.0, "std": 1.0},
        weight=1.0,
    )
    body_ang_vel: mdp2.Reward | None = mdp2.Reward(
        rewards.gaussian_tracking,
        inputs={"error_sq": mdp2.quantities.body_ang_vel_error},
        params={"scale": 1.0, "std": 3.14},
        weight=1.0,
    )
    root_pos: mdp2.Reward | None = mdp2.Reward(
        rewards.gaussian_tracking,
        inputs={"error_sq": mdp2.quantities.root_pos_error},
        params={"scale": 1.0, "std": 0.3},
        weight=0.5,
    )
    root_ori: mdp2.Reward | None = mdp2.Reward(
        rewards.gaussian_tracking,
        inputs={"error_sq": mdp2.quantities.root_ori_error},
        params={"scale": 1.0, "std": 0.4},
        weight=0.5,
    )
    action_rate: mdp2.Reward | None = mdp2.Reward(
        mdp2.mdp.value,
        inputs={"value": mdp2.quantities.action_change},
        weight=-0.1,
    )
    joint_limit: mdp2.Reward | None = mdp2.Reward(
        mdp2.mdp.value,
        inputs={"value": mdp2.quantities.joint_limit_excess},
        weight=-2.0,
    )

    def weights(self) -> dict[str, float]:
        """Weights of the eight built-in rewards. Removed or replaced ones are zero."""
        return {
            name: float(getattr(self, name).weight) if self._is_builtin(name) else 0.0
            for name in BUILTIN_REWARDS
        }

    def stds(self) -> dict[str, float]:
        """Widths of the built-in rewards that have one."""
        return {
            name: float(
                (getattr(self, name) if self._is_builtin(name) else builtin).params[
                    "std"
                ]
            )
            for name, builtin in BUILTIN_REWARDS.items()
            if "std" in builtin.params
        }

    def _is_builtin(self, name: str) -> bool:
        """Whether ``name`` still has its original formula and inputs."""
        term, builtin = getattr(self, name), BUILTIN_REWARDS.get(name)
        return (
            term is not None
            and builtin is not None
            and term == replace(builtin, params=term.params, weight=term.weight)
            and term.params.keys() == builtin.params.keys()
        )


BUILTIN_REWARDS: dict[str, mdp2.Reward] = vars(G1TrackingRewards())


@configclass
class G1TrackingTerminations:
    """Set a field to None to remove that termination."""

    time_out = mdp2.Termination(
        mdp2.Term(torch=terminations.time_out),
        inputs={"length": mdp2.episode_length},
        params={"limit": 500, "enabled": True},
        time_out=True,
    )
    reference_finished = mdp2.Termination(
        mdp2.Term(torch=terminations.reference_finished),
        inputs={"reference": mdp2.commands.reference, "frame": mdp2.quantities.frame},
        params={"enabled": True},
        time_out=True,
    )
    tracking_failed = mdp2.Termination(
        mdp2.Term(torch=terminations.tracking_failed),
        inputs={
            "live": mdp2.quantities.live,
            "reference": mdp2.commands.reference,
            "frame": mdp2.quantities.frame,
        },
        params={"enabled": True},
    )
