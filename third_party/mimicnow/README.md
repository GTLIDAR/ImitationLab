# MimicNow leg clearance model

[wangyenjen/MimicNow at 5b88138e0ceebb16f29b692da0d216090c216c86](https://github.com/wangyenjen/MimicNow/tree/5b88138e0ceebb16f29b692da0d216090c216c86)
provides [the original weights](https://github.com/wangyenjen/MimicNow/blob/5b88138e0ceebb16f29b692da0d216090c216c86/data/g1_description/leg_gap_net.pt)
and the [Apache 2.0 license](LICENSE). Both files are unchanged.

The SHA-256 of `leg_gap_net.pt` is
`84d78c5c14b053a59f7680de97bd5c6fe6f0e476216e9f218cd659ec96287a9e`.

[The local adapter](../../imitationlab/envs/isaaclab/task_model/g1_leg_gap.py)
adapts `mimicnow/self_collision.py` and `mimicnow/start_state.py` for Isaac Lab
joint order and verified weights-only loading. The network estimates the minimum
left-to-right leg gap in metres from twelve Unitree SDK joint angles. The
upstream fit covers −0.08 to 0.10 m. Its output is an estimate of clearance
and cannot guarantee a collision-free pose.
