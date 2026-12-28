"""Author paired functions while retaining native MDP2 terms and dispatch."""

from inspect import Parameter, signature

import warp as wp
from isaaclab_experimental import mdp2


def paired_term(cls):
    """Pair a vectorized torch function with a per-world Warp function.

    The Warp member may be a plain static function or an existing wp.func.
    Both implementations take the same named inputs, in order, after world.
    """
    torch_fn = getattr(cls, "torch", None)
    warp_fn = getattr(cls, "warp", None)
    if not callable(torch_fn) or not callable(warp_fn):
        raise TypeError(f"{cls.__name__} requires both torch and warp functions")
    raw = warp_fn.func if isinstance(warp_fn, wp.Function) else warp_fn
    args = signature(torch_fn).parameters
    warp_args = signature(raw).parameters
    if tuple(warp_args) != ("world", *args):
        raise TypeError(
            f"{cls.__name__}.warp must accept world followed by {tuple(args)}, got {tuple(warp_args)}"
        )
    for name, arg in (*args.items(), *warp_args.items()):
        if name in ("self", "cls") or arg.kind != Parameter.POSITIONAL_OR_KEYWORD:
            raise TypeError(
                f"{cls.__name__}: expected a static function with named arguments, got {arg}"
            )
    if warp_args["world"].annotation not in (int, "int"):
        raise TypeError(f"{cls.__name__}.warp must declare world: int")
    torch_fn.__paired_term__ = True
    return mdp2.Term(
        torch=torch_fn,
        warp=warp_fn if isinstance(warp_fn, wp.Function) else wp.func(warp_fn),
    )
