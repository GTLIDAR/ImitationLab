"""Reference timing shared by native Isaac Lab MDP2 tracking tasks."""

from isaaclab_experimental import mdp2


def _reset_reference(mask, command, start: int):
    command.masked_fill_(mask, float(start))


def _frame(start, length, last: int):
    # MDP2 increments length before scoring and resets it before the next observation.
    return (start.int() + length).clamp_max(last).float()


def reference_clock(last_frame: int, start_frame: int = 0):
    """Return task commands and quantities for one clip, with inclusive frame bounds.

    Only the reset offset lives in a float32 command. MDP2 owns the integer
    step counter. Both the score and final observation read the post-action
    frame, even when another world in the batch is resetting.
    """
    if not 0 <= start_frame < last_frame <= 2**24:
        raise ValueError("Expected 0 <= start_frame < last_frame <= 2**24")
    commands = {
        "reference": mdp2.Command(
            mdp2.Term(torch=_reset_reference), params={"start": start_frame}
        )
    }
    quantities = {
        "frame": mdp2.Quantity(
            mdp2.Term(torch=_frame),
            inputs={"start": mdp2.commands.reference, "length": mdp2.episode_length},
            params={"last": last_frame},
        )
    }
    return commands, quantities
