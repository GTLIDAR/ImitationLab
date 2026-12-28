"""Native MDP2 terms of the G1 checkpoint contract."""

from dataclasses import replace
from inspect import signature

from isaaclab.utils import configclass
from isaaclab_experimental import mdp2

from imitationlab.envs.isaaclab.task_model.g1_math import G1Reward

from ..common.measurements import column_quantity
from .mdp import actions, events, kinematics, metrics, observations
from .mdp.commands import motion_reference
from .mdp.kinematics import (
    CONTEXT_DIM,
    CRITIC_EXPLICIT_DIM,
    HISTORY,
    NUM_JOINTS,
    POLICY_EXPLICIT_DIM,
    PROPRIO_DIM,
    STATE_DIM,
)
from .mdp.rewards import ERROR_NAMES
from .motion_tracking_env_cfg import G1TrackingRewards, G1TrackingTerminations

robot = mdp2.Entity("robot")
origins = mdp2.Entity("scene").env_origins
rank = mdp2.term_state("events.reference", "rank")
start = mdp2.term_state("events.reference", "start")
context = mdp2.term_state("events.reference", "context")
states = mdp2.term_state("events.history", "states")
past_actions = mdp2.term_state("events.history", "actions")
proprio = mdp2.term_state("events.history", "proprio")


@configclass
class ActionsCfg:
    joint_pos = mdp2.Action(
        mdp2.Term(torch=actions.joint_position, shape=("worlds", NUM_JOINTS)),
        inputs={"context": context},
        outputs={"target": robot.joint_pos_target},
    )


@configclass
class EventsCfg:
    reference = mdp2.Event(
        mdp2.Term(
            torch=events.reset_reference,
            init=events.randomize_startup,
            state={
                "context": mdp2.State(("worlds", CONTEXT_DIM), persistent=True),
                "rank": mdp2.State(persistent=True),
                "start": mdp2.State(persistent=True),
            },
        ),
        inputs={"terminated": mdp2.terminated, "robot": robot},
        params={"randomize_context": True, "clean_friction": 1.0},
    )
    # A separate owner lets the history update read the command's frame while
    # the reset reads the freshly selected anchor, before commands resample.
    history = mdp2.Event(
        mdp2.Term(
            torch=mdp2.Implementation(
                events.reset_history, update=events.advance_history
            ),
            state={
                "states": mdp2.State(("worlds", HISTORY, STATE_DIM), persistent=True),
                "actions": mdp2.State(("worlds", HISTORY, NUM_JOINTS), persistent=True),
                "proprio": mdp2.State(
                    ("worlds", HISTORY, PROPRIO_DIM), persistent=True
                ),
                "push_flag": mdp2.State(("worlds", 1), persistent=True),
            },
        ),
        inputs={
            "context": context,
            "origins": origins,
            "rank": rank,
            "start": start,
            "live": mdp2.quantities.live,
            "frame": mdp2.quantities.frame,
            "action": mdp2.last_action,
        },
        outputs={
            "pose": robot.root_link_pose_w,
            "com_vel": robot.root_com_vel_w,
            "q": robot.joint_pos,
            "qd": robot.joint_vel,
            "target": robot.joint_pos_target,
        },
        params={
            "reset_noise": True,
            "observation_noise": True,
            "reset_shoulder_guard": False,
        },
    )


@configclass
class CommandsCfg:
    reference = mdp2.Command(
        mdp2.Term(torch=motion_reference.publish_reference, shape=("worlds", 2)),
        inputs={"rank": rank, "start": start},
    )


@configclass
class QuantitiesCfg:
    frame = mdp2.Quantity(
        mdp2.Term(torch=motion_reference.frame),
        inputs={"reference": mdp2.commands.reference, "length": mdp2.episode_length},
    )
    live = mdp2.Quantity(
        mdp2.Term(
            torch=kinematics.live,
            init=kinematics.init_live,
            shape=("worlds", STATE_DIM),
        ),
        inputs={
            "pose": robot.root_link_pose_w,
            "com_vel": robot.root_com_vel_w,
            "q": robot.joint_pos,
            "qd": robot.joint_vel,
            "origins": origins,
        },
    )
    tracking_errors = mdp2.Quantity(
        mdp2.Term(
            torch=metrics.tracking_errors,
            init=metrics.init_errors,
            shape=("worlds", len(ERROR_NAMES)),
        ),
        inputs={
            "live": mdp2.quantities.live,
            "action": mdp2.last_action,
            "actions": past_actions,
            "reference": mdp2.commands.reference,
            "frame": mdp2.quantities.frame,
            "body_pose": robot.body_link_pose_w,
            "body_com_vel": robot.body_com_vel_w,
            "origins": origins,
        },
        params={"heading_velocity": False},
    )
    body_pos_error = column_quantity(mdp2.quantities.tracking_errors, 0)
    body_ori_error = column_quantity(mdp2.quantities.tracking_errors, 1)
    body_lin_vel_error = column_quantity(mdp2.quantities.tracking_errors, 2)
    body_ang_vel_error = column_quantity(mdp2.quantities.tracking_errors, 3)
    root_pos_error = column_quantity(mdp2.quantities.tracking_errors, 4)
    root_ori_error = column_quantity(mdp2.quantities.tracking_errors, 5)
    action_change = column_quantity(mdp2.quantities.tracking_errors, 6)
    joint_limit_excess = column_quantity(mdp2.quantities.tracking_errors, 7)


def _observation(fn, width, **inputs):
    return mdp2.Observation(mdp2.Term(torch=fn, shape=("worlds", width)), inputs=inputs)


def _history(source, columns, start=0):
    """Read the selected columns straight into current and terminal observations."""
    return mdp2.Observation(
        mdp2.Term(
            torch=observations.read_history,
            warp=observations.read_history_wp,
            shape=("worlds", HISTORY * columns),
        ),
        inputs={"history": source},
        params={"start": start, "columns": columns},
    )


@configclass
class StateCfg(mdp2.ObservationGroup):
    concatenate: bool = False
    root_state = _history(states, 13)
    joint_state = _history(states, NUM_JOINTS * 2, start=13)
    last_action = _history(past_actions, NUM_JOINTS)
    reference_cursor = _observation(
        observations.cursor,
        3,
        reference=mdp2.commands.reference,
        frame=mdp2.quantities.frame,
        length=mdp2.episode_length,
    )
    sim_context = _observation(observations.context_value, CONTEXT_DIM, context=context)
    push_flag = _observation(
        observations.context_value,
        1,
        context=mdp2.term_state("events.history", "push_flag"),
    )
    proprio_history = _history(proprio, PROPRIO_DIM)


def _features(fn, width, **inputs):
    return mdp2.Observation(
        mdp2.Term(torch=fn, init=observations.init_features, shape=("worlds", "width")),
        inputs={
            "reference": mdp2.commands.reference,
            "frame": mdp2.quantities.frame,
            "live": mdp2.quantities.live,
            **inputs,
        },
        params={"width": width},
    )


@configclass
class PolicyCfg(mdp2.ObservationGroup):
    concatenate: bool = False
    features = _features(
        observations.policy_features, POLICY_EXPLICIT_DIM, proprio=proprio
    )


@configclass
class CriticCfg(mdp2.ObservationGroup):
    concatenate: bool = False
    features = _features(
        observations.critic_features, CRITIC_EXPLICIT_DIM, context=context
    )


@configclass
class ObservationsCfg:
    state: StateCfg = StateCfg()
    policy: PolicyCfg | None = PolicyCfg()
    critic: CriticCfg | None = CriticCfg()


@configclass
class G1TaskCfg(mdp2.TaskCfg):
    actions: ActionsCfg = ActionsCfg()
    events: EventsCfg = EventsCfg()
    commands: CommandsCfg = CommandsCfg()
    quantities: QuantitiesCfg = QuantitiesCfg()
    observations: ObservationsCfg = ObservationsCfg()
    rewards: G1TrackingRewards = G1TrackingRewards()
    terminations: G1TrackingTerminations = G1TrackingTerminations()

    def imagined_termination(self) -> tuple[bool, tuple[str, ...]]:
        """Only tracking failure ends an imagined transition. Timeouts bootstrap."""
        terms = self.to_task_cfg().terminations
        failures = {
            name: use
            for name, use in terms.items()
            if use is not None and not use.time_out
        }
        failure = failures.get("tracking_failed")
        if failure is None:
            return False, tuple(failures)
        expected = G1TrackingTerminations().tracking_failed
        if (
            failure == replace(expected, params=failure.params)
            and failure.params.keys() == expected.params.keys()
        ):
            failures.pop("tracking_failed")
        return bool(failure.params.get("enabled", True)), tuple(failures)

    def imagined_rewards(self) -> tuple[dict[str, G1Reward], tuple[str, ...]]:
        """Bind Torch functions once, outside capture and the differentiable rollout.

        FK supplies the eight standard errors. A different upstream calculation
        needs a corresponding imagined implementation before BPTT can use it.
        """
        task = self.to_task_cfg()
        quantities = task.quantities
        default = QuantitiesCfg()
        measured = quantities.get("tracking_errors")
        standard = (
            measured is not None
            and measured
            == replace(
                default.tracking_errors, params=measured.params, record=measured.record
            )
            and measured.params.keys() == default.tracking_errors.params.keys()
            and all(
                quantities.get(key) == getattr(default, key)
                for key in ("live", "frame")
            )
            and task.commands.get("reference") == CommandsCfg().reference
        )
        available = {
            getattr(mdp2.quantities, key): key
            for key in ERROR_NAMES
            if standard
            and quantities.get(key) is not None
            and quantities[key]
            == replace(getattr(default, key), record=quantities[key].record)
        }
        bound, unsupported = {}, []
        for name, use in task.rewards.items():
            if use is None:
                continue
            term = use.term
            impl = term.torch
            params = {**term.params, **use.params}
            if (
                impl is None
                or impl.update is not None
                or impl.reset is not None
                or (
                    term.warp is not None
                    and (term.warp.update is not None or term.warp.reset is not None)
                )
                or term.state
                or term.random
                or term.init is not None
                or use.when is not None
                or use.scale is not None
                or not isinstance(use.weight, (int, float))
                or not all(isinstance(value, (int, float)) for value in params.values())
                or not use.inputs
                or not all(key in available for key in use.inputs.values())
                or name == "contact"
            ):
                unsupported.append(name)
                continue
            inputs = {arg: available[key] for arg, key in use.inputs.items()}
            try:
                signature(impl.compute).bind(**inputs, **params)
            except (TypeError, ValueError):
                unsupported.append(name)
                continue
            bound[name] = G1Reward(impl.compute, inputs, params, float(use.weight))
        if task.subtasks:
            unsupported.extend(f"subtask.{key}" for key in task.subtasks)
        return bound, tuple(unsupported)
