"""Give one column of a measurement table its own name in the task."""

import warp as wp
from isaaclab_experimental import mdp2

from imitationlab.envs.isaaclab.mdp import paired_term


@paired_term
class read_column:
    @staticmethod
    def torch(table, column):
        return table[:, column]

    @staticmethod
    def warp(world: int, table: wp.array2d(dtype=float), column: int) -> float:
        return table[world, column]


def column_quantity(table, column: int) -> mdp2.Quantity:
    return mdp2.Quantity(
        read_column, inputs={"table": table}, params={"column": column}
    )
