"""Living Agent v0: a small mind that learns as it lives.

Brief: ``docs/research/refs/2026-12-03_living-agent-v0-brief.md``. Brian,
2026-12-10 (``docs/DECISIONS.md``): v0 is its own thing, an experiment to learn
whether this approach could be useful for Luthi. It reuses the living layer
and touches nothing in the 768x8 line.

Built so far: step 1 of the brief, the world and the body (``world``), and two
stand-in walkers that are not minds (``walkers``). There is no mind here yet,
so nothing in this package lives.
"""

from luthi.agent0.world import (
    ACTIONS,
    EDGE,
    EMPTY,
    Observation,
    StepInfo,
    World,
    WorldConfig,
)

__all__ = [
    "ACTIONS",
    "EDGE",
    "EMPTY",
    "Observation",
    "StepInfo",
    "World",
    "WorldConfig",
]
