"""Model-based learner settings for ``imitation-g1-v1`` (learned model + BPTT).

The agent reads only the env's clean ``state`` observation group and builds its
policy features, reward and termination itself through the task model
(``imitationlab.envs.isaaclab.task_model.g1_task``). The SuperMimic, SVG and
DiffSR learners share these defaults; the launcher and the recipes in
``experiments/recipes/g1/`` select the learner and its packed-data settings.
"""

from isaaclab.utils.configclass import configclass

from imitationlab.algorithms.common.model_based.config import ModelBasedTrainerConfig

EXPLICIT_TASK = "imitationlab.envs.isaaclab.task_model.g1_task:G1TrackingTask"
LATENT_TASK = "imitationlab.envs.isaaclab.task_model.g1_task:G1LatentTrackingTask"


@configclass
class G1MBRLConfig(ModelBasedTrainerConfig):
    """SuperMimic recipe: k = 8, H = 32, 4096 imagined rollouts, gamma 0.99."""

    command_space: str = "model_based"

    def __post_init__(self):
        super().__post_init__()
        self.policy.input_keys = [
            ("state", "root_state"),
            ("state", "joint_state"),
            ("state", "last_action"),
            ("state", "reference_cursor"),
            ("state", "sim_context"),
            ("state", "proprio_history"),
        ]
        self.value_function = None
        self.loss.gamma = 0.99
        self.collector.total_frames = 10_000_000_000
        self.collector.frames_per_batch = 1
        self.save_interval = 50_000_000  # frames
        self.trainer.progress_bar = False
        self.mbrl.task_model = EXPLICIT_TASK
        self.mbrl.goal = "explicit"
        self.mbrl.action_clip = 20.0

    def sync_input_keys(self) -> None:
        """The agent reads the fixed ``state`` group; nothing to derive."""
        return

    def bind_env_config(self, env_cfg):
        """A frozen command encoder on the env selects the latent task model."""
        if env_cfg.skill_encoder_path and self.mbrl.task_model == EXPLICIT_TASK:
            self.mbrl.task_model = LATENT_TASK
            self.mbrl.goal = "z"
