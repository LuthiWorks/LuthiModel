"""Two stand-in walkers for the v0 world. Neither is a mind and neither learns.

They exist to measure the world before a mind lives in it:

- ``RandomWalker`` picks moves by chance. It shows what the world does to a
  body that knows nothing.
- ``RoundWalker`` reads the truth from the scaffold side, which no mind may,
  and walks round the resources in turn, filling each need. It is the check
  that every need can be met by the body's own moves.
"""

from __future__ import annotations

import torch

from luthi.agent0.world import ACTIONS, World


class RandomWalker:
    def __init__(self, seed: int = 0):
        self._gen = torch.Generator().manual_seed(seed)

    def act(self, world: World) -> int:
        return int(torch.randint(len(ACTIONS), (1,), generator=self._gen))


class RoundWalker:
    """Walk to each resource in turn and stand there until the need is full."""

    def __init__(self):
        self._target = 0

    def act(self, world: World) -> int:
        n = world.config.n_needs
        cells = world.resource_cells()
        row, col = world._pos
        # Leave a full need's resource for the next one.
        if (row, col) == cells[self._target] and world._needs[self._target] >= 1.0:
            self._target = (self._target + 1) % n
        goal_row, goal_col = cells[self._target]
        if row > goal_row:
            return 1
        if row < goal_row:
            return 2
        if col > goal_col:
            return 3
        if col < goal_col:
            return 4
        return 0


def walk(world: World, walker, steps: int) -> list:
    """Run a walker for ``steps`` world steps. Returns every StepInfo."""
    _, info = world.first()
    infos = [info]
    for _ in range(steps):
        action = None if world.dormant else walker.act(world)
        _, info = world.step(action)
        infos.append(info)
    return infos
