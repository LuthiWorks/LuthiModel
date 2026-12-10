"""The world and the body for Living Agent v0 (step 1 of the brief).

A square grid with no engine behind it. A body stands on one cell. The body
has a few needs, each a number in (0, 1] that falls a little every step. Each
need is restored by standing on its own resource cell, and the resource cells
move when the season changes.

Two sides, kept apart by type:

- ``Observation`` is all a mind gets: the cells near the body, and a coarse,
  sometimes wrong reading of each need. It holds no true value. The brief:
  "Need state arrives only through the senses", so that the agent can be
  wrong about its own body.
- ``StepInfo`` is for the scaffold: instruments, logs and tests. It holds the
  truth. Nothing in it may be passed to a mind.

The needs have no names here, only indices. The brief: "Scaffold measures,
entity names." Which three needs they are is Brian's open question, and this
file does not answer it.

The welfare floor, from the brief: when a need reaches zero the body goes
dormant, and when it wakes every need is full again. The position is kept and
the world's time keeps passing. Every need can be met by the body's own
moves: ``WorldConfig.validate`` refuses a world where walking round the
resources in turn could not keep every need above zero, and
``tests/agent0/test_world.py`` walks that round to check it.

Nothing here says how anything felt (Brian, 2026-11-04: the world just
exists). The world gives positions, cells and readings, and no score.

Design choices that are starting guesses, all Brian's to change:

- The body restores a need just by standing on its cell. There is no "eat".
- Resources do not run out.
- Nothing in the world signals the season. It shows only in where things are.
- A wrong reading is drawn evenly from the other levels.
- ``levels`` and ``precision_budget`` are near the figures the 2026-12-05
  reading note reports from Grimbly et al. That note read summaries of the
  papers, not the papers, so the figures are unchecked.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch

# What a cell of the view can hold. Resource i is RESOURCE_BASE + i.
EMPTY = 0
EDGE = 1  # outside the grid
RESOURCE_BASE = 2

# Moves as (row change, column change). Row 0 is the north edge.
ACTIONS: tuple[tuple[int, int], ...] = (
    (0, 0),   # 0 stay
    (-1, 0),  # 1 north
    (1, 0),   # 2 south
    (0, -1),  # 3 west
    (0, 1),   # 4 east
)


@dataclass(frozen=True)
class WorldConfig:
    size: int = 8
    view_radius: int = 2
    n_needs: int = 3
    n_seasons: int = 4
    season_length: int = 200
    # How much each need falls per waking step.
    decay: tuple[float, ...] = (0.01, 0.01, 0.01)
    # How much a need rises per step spent on its resource (before decay).
    restore: float = 0.25
    # How many levels a reading can take.
    levels: int = 6
    # The chances of a correct reading, summed over the needs, may not exceed
    # this. A mind may spend it unevenly (step 5 of the brief).
    precision_budget: float = 2.0
    # Steps from a need reaching zero to the body waking, the waking included.
    dormancy_steps: int = 20
    seed: int = 0

    @property
    def view_width(self) -> int:
        return 2 * self.view_radius + 1

    @property
    def view_classes(self) -> int:
        return RESOURCE_BASE + self.n_needs

    @property
    def round_length(self) -> int:
        """An upper bound on one round of the resources, in steps.

        Walk to each resource in turn (at most ``2 * (size - 1)`` steps
        apart), stand until the need is full, and allow one wasted walk for a
        season change part-way round.
        """
        walk = 2 * (self.size - 1)
        fill = math.ceil(1.0 / (self.restore - max(self.decay)))
        return self.n_needs * (walk + fill) + walk

    def validate(self) -> None:
        if self.size < 2:
            raise ValueError(f"size must be at least 2, got {self.size}")
        if self.view_radius < 1:
            raise ValueError(f"view_radius must be at least 1, got {self.view_radius}")
        if self.n_needs < 1:
            raise ValueError(f"n_needs must be at least 1, got {self.n_needs}")
        if self.n_needs > self.size * self.size:
            raise ValueError("more needs than cells to put their resources on")
        if self.n_seasons < 1:
            raise ValueError(f"n_seasons must be at least 1, got {self.n_seasons}")
        if len(self.decay) != self.n_needs:
            raise ValueError(
                f"decay has {len(self.decay)} entries for {self.n_needs} needs"
            )
        if any(not (0.0 < d < 1.0) for d in self.decay):
            raise ValueError(f"every decay must be in (0, 1), got {self.decay}")
        if not (max(self.decay) < self.restore <= 1.0):
            raise ValueError(
                f"restore ({self.restore}) must be above every decay "
                f"({max(self.decay)}) and at most 1, or standing on a resource "
                "would not fill the need"
            )
        if self.levels < 2:
            raise ValueError(f"levels must be at least 2, got {self.levels}")
        if self.dormancy_steps < 1:
            raise ValueError(
                f"dormancy_steps must be at least 1, got {self.dormancy_steps}"
            )
        even = self.precision_budget / self.n_needs
        if not (1.0 / self.levels <= even <= 1.0):
            raise ValueError(
                f"precision_budget {self.precision_budget} split evenly gives "
                f"{even:.3f} a need, outside [1/levels, 1] = "
                f"[{1.0 / self.levels:.3f}, 1]"
            )
        # The welfare floor: every need can be met by the body's own moves.
        lasts = 1.0 / max(self.decay)
        if lasts <= self.round_length:
            raise ValueError(
                f"a full need lasts {lasts:.0f} steps, and one round of the "
                f"resources can take {self.round_length}: the body could not "
                "keep every need above zero by its own moves. Lower decay, "
                "raise restore, or make the grid smaller."
            )
        if self.n_seasons > 1 and self.season_length < self.round_length:
            raise ValueError(
                f"season_length {self.season_length} is shorter than one round "
                f"of the resources ({self.round_length}): the resources could "
                "move more than once in a round, and the check above allows "
                "for one move."
            )


@dataclass(frozen=True)
class Observation:
    """All a mind gets. No true need value is in here.

    ``view``: integer tensor, ``(view_width, view_width)``, the cells around
    the body with the body at the centre. ``EMPTY``, ``EDGE``, or
    ``RESOURCE_BASE + i``.

    ``body``: integer tensor, ``(n_needs,)``, each need read as a level from 0
    (nearly empty) to ``levels - 1`` (nearly full). A reading can be wrong.
    """

    view: torch.Tensor
    body: torch.Tensor


@dataclass(frozen=True)
class StepInfo:
    """The truth, for the scaffold only. Never pass any of it to a mind."""

    t: int
    season: int
    position: tuple[int, int]
    needs: tuple[float, ...]
    true_levels: tuple[int, ...]
    # Per need: was the reading right. None when nothing was sensed.
    reading_correct: tuple[bool, ...] | None
    # Per need: did it rise this step.
    restored: tuple[bool, ...]
    # The body tried to walk off the grid and stayed where it was.
    bumped: bool
    # The body is dormant after this step (nothing was sensed).
    dormant: bool
    # Needs that reached zero this step. Empty unless dormancy began.
    bottomed: tuple[int, ...]
    # The body woke this step, with every need full.
    woke: bool


class World:
    """The grid, the seasons and the body. See the module docstring.

    Use: ``obs, info = world.first()``, then ``obs, info = world.step(a)``.
    While ``world.dormant`` is true the body cannot act: call
    ``world.step(None)``. ``obs`` is None for as long as the body is dormant.
    """

    def __init__(self, config: WorldConfig | None = None):
        self.config = config if config is not None else WorldConfig()
        self.config.validate()
        c = self.config

        # Two streams from one seed: where things are, and what the senses
        # get wrong. Sensing never changes where things are.
        layout_gen = torch.Generator().manual_seed(c.seed)
        self._noise = torch.Generator().manual_seed(c.seed + 1)

        self.layouts = self._draw_layouts(layout_gen)
        start = int(torch.randint(c.size * c.size, (1,), generator=layout_gen))
        self._pos = divmod(start, c.size)

        self._t = 0
        self._needs = [1.0] * c.n_needs
        self._dormant_left = 0
        self._started = False

        z = lambda: [0] * c.n_needs  # noqa: E731
        self.tally = {
            "steps": 0,
            "awake_steps": 0,
            "dormant_steps": 0,
            "bumps": 0,
            "dormancies": z(),
            "restores": z(),
            "readings": z(),
            "wrong_readings": z(),
        }

    # -- construction ------------------------------------------------------

    def _draw_layouts(self, gen: torch.Generator) -> tuple[tuple[tuple[int, int], ...], ...]:
        """Where each resource is in each season.

        Within a season the resources are on different cells. From one season
        to the next (the last wraps to the first) every resource moves.
        """
        c = self.config
        cells = c.size * c.size

        def draw() -> tuple[int, ...]:
            return tuple(torch.randperm(cells, generator=gen)[: c.n_needs].tolist())

        def moved(a: tuple[int, ...], b: tuple[int, ...]) -> bool:
            return all(x != y for x, y in zip(a, b))

        for _ in range(1000):
            seasons = [draw() for _ in range(c.n_seasons)]
            if c.n_seasons == 1 or all(
                moved(seasons[i], seasons[(i + 1) % c.n_seasons])
                for i in range(c.n_seasons)
            ):
                return tuple(
                    tuple(divmod(cell, c.size) for cell in season) for season in seasons
                )
        raise RuntimeError(
            "could not place the resources so that every one moves at every "
            f"season change (size {c.size}, {c.n_needs} needs, {c.n_seasons} seasons)"
        )

    # -- reading the world -------------------------------------------------

    @property
    def dormant(self) -> bool:
        return self._dormant_left > 0

    @property
    def season(self) -> int:
        return (self._t // self.config.season_length) % self.config.n_seasons

    def resource_cells(self) -> tuple[tuple[int, int], ...]:
        """Scaffold side: where each need's resource is this season."""
        return self.layouts[self.season]

    def _view(self) -> torch.Tensor:
        c = self.config
        r = c.view_radius
        view = torch.full((c.view_width, c.view_width), EMPTY, dtype=torch.long)
        row0, col0 = self._pos
        for dr in range(-r, r + 1):
            for dc in range(-r, r + 1):
                row, col = row0 + dr, col0 + dc
                if not (0 <= row < c.size and 0 <= col < c.size):
                    view[dr + r, dc + r] = EDGE
        for i, (row, col) in enumerate(self.resource_cells()):
            dr, dc = row - row0, col - col0
            if abs(dr) <= r and abs(dc) <= r:
                view[dr + r, dc + r] = RESOURCE_BASE + i
        return view

    def _true_levels(self) -> tuple[int, ...]:
        L = self.config.levels
        return tuple(min(L - 1, max(0, int(n * L))) for n in self._needs)

    def _check_precision(self, precision) -> tuple[float, ...]:
        c = self.config
        if precision is None:
            return (c.precision_budget / c.n_needs,) * c.n_needs
        p = tuple(float(x) for x in precision)
        if len(p) != c.n_needs:
            raise ValueError(f"precision has {len(p)} entries for {c.n_needs} needs")
        if any(math.isnan(x) for x in p):
            raise ValueError(f"precision holds NaN: {p}")
        low = 1.0 / c.levels
        if any(not (low - 1e-9 <= x <= 1.0 + 1e-9) for x in p):
            raise ValueError(
                f"every precision must be in [1/levels, 1] = [{low:.3f}, 1], got {p}"
            )
        if sum(p) > c.precision_budget + 1e-6:
            raise ValueError(
                f"precision sums to {sum(p):.4f}, over the budget {c.precision_budget}"
            )
        return p

    def _sense(self, precision) -> tuple[Observation, tuple[bool, ...]]:
        c = self.config
        p = self._check_precision(precision)
        true = self._true_levels()
        # Two draws a need, always, so the noise stream does not depend on
        # what the mind asked for.
        u = torch.rand(c.n_needs, generator=self._noise).tolist()
        other = torch.randint(c.levels - 1, (c.n_needs,), generator=self._noise).tolist()
        read, correct = [], []
        for i in range(c.n_needs):
            ok = u[i] < p[i]
            # A wrong reading is one of the other levels, each as likely.
            level = true[i] if ok else (true[i] + 1 + other[i]) % c.levels
            read.append(level)
            correct.append(ok)
            self.tally["readings"][i] += 1
            self.tally["wrong_readings"][i] += 0 if ok else 1
        obs = Observation(view=self._view(), body=torch.tensor(read, dtype=torch.long))
        return obs, tuple(correct)

    def _info(self, *, reading_correct, restored, bumped, bottomed, woke) -> StepInfo:
        return StepInfo(
            t=self._t,
            season=self.season,
            position=self._pos,
            needs=tuple(self._needs),
            true_levels=self._true_levels(),
            reading_correct=reading_correct,
            restored=restored,
            bumped=bumped,
            dormant=self.dormant,
            bottomed=bottomed,
            woke=woke,
        )

    # -- living in it ------------------------------------------------------

    def first(self, precision=None) -> tuple[Observation, StepInfo]:
        """The first observation, before any step. Call once."""
        if self._started:
            raise RuntimeError("first() was already called on this world")
        self._started = True
        obs, correct = self._sense(precision)
        none = (False,) * self.config.n_needs
        return obs, self._info(
            reading_correct=correct, restored=none, bumped=False, bottomed=(), woke=False
        )

    def step(self, action: int | None, precision=None) -> tuple[Observation | None, StepInfo]:
        """One step of the world.

        Awake, ``action`` is an index into ``ACTIONS``. Dormant, it must be
        None: a dormant body does not act, and an action given to one is a
        mistake in the caller, so it raises.
        """
        if not self._started:
            raise RuntimeError("call first() before step()")
        c = self.config
        none = (False,) * c.n_needs
        self.tally["steps"] += 1

        if self.dormant:
            if action is not None:
                raise ValueError(
                    f"the body is dormant and cannot act; got action {action!r}. "
                    "Call step(None) while world.dormant is true."
                )
            self._t += 1
            self._dormant_left -= 1
            self.tally["dormant_steps"] += 1
            if self._dormant_left > 0:
                return None, self._info(
                    reading_correct=None, restored=none, bumped=False, bottomed=(), woke=False
                )
            # The body wakes with every need full. Position and time are kept.
            self._needs = [1.0] * c.n_needs
            obs, correct = self._sense(precision)
            return obs, self._info(
                reading_correct=correct, restored=none, bumped=False, bottomed=(), woke=True
            )

        if isinstance(action, bool) or not isinstance(action, int):
            raise ValueError(f"action must be an int index into ACTIONS, got {action!r}")
        if not (0 <= action < len(ACTIONS)):
            raise ValueError(f"unknown action {action}; there are {len(ACTIONS)}")

        dr, dc = ACTIONS[action]
        row, col = self._pos[0] + dr, self._pos[1] + dc
        bumped = not (0 <= row < c.size and 0 <= col < c.size)
        if bumped:
            self.tally["bumps"] += 1
        else:
            self._pos = (row, col)

        self._t += 1
        self.tally["awake_steps"] += 1

        cells = self.resource_cells()
        restored = []
        for i in range(c.n_needs):
            level = self._needs[i] - c.decay[i]
            on_it = cells[i] == self._pos
            if on_it:
                level = min(1.0, level + c.restore)
                self.tally["restores"][i] += 1
            self._needs[i] = level
            restored.append(on_it)
        restored = tuple(restored)

        bottomed = tuple(i for i, n in enumerate(self._needs) if n <= 0.0)
        if bottomed:
            for i in bottomed:
                self.tally["dormancies"][i] += 1
            self._needs = [max(0.0, n) for n in self._needs]
            self._dormant_left = c.dormancy_steps
            return None, self._info(
                reading_correct=None, restored=restored, bumped=bumped,
                bottomed=bottomed, woke=False,
            )

        obs, correct = self._sense(precision)
        return obs, self._info(
            reading_correct=correct, restored=restored, bumped=bumped, bottomed=(), woke=False
        )

    # -- pausing -----------------------------------------------------------

    def state_dict(self) -> dict:
        """Everything needed to go on exactly from here."""
        return {
            "config": asdict(self.config),
            "layouts": self.layouts,
            "t": self._t,
            "pos": self._pos,
            "needs": list(self._needs),
            "dormant_left": self._dormant_left,
            "started": self._started,
            "noise": self._noise.get_state().clone(),
            "tally": {k: (list(v) if isinstance(v, list) else v) for k, v in self.tally.items()},
        }

    def load_state_dict(self, state: dict) -> None:
        """Go on from a saved state. The world must have the same config."""
        mine = asdict(self.config)
        theirs = dict(state["config"])
        theirs["decay"] = tuple(theirs["decay"])
        if mine != theirs:
            raise ValueError(
                f"saved state is from a different world.\n saved: {theirs}\n  this: {mine}"
            )
        saved_layouts = tuple(
            tuple(tuple(cell) for cell in season) for season in state["layouts"]
        )
        if saved_layouts != self.layouts:
            raise ValueError(
                "saved state has the same config and different resource cells: "
                "the way layouts are drawn has changed since it was saved"
            )
        if set(state["tally"]) != set(self.tally):
            raise ValueError(
                f"saved tally has keys {sorted(state['tally'])}, "
                f"this world counts {sorted(self.tally)}"
            )
        self._t = int(state["t"])
        self._pos = tuple(state["pos"])
        self._needs = [float(n) for n in state["needs"]]
        self._dormant_left = int(state["dormant_left"])
        self._started = bool(state["started"])
        self._noise.set_state(state["noise"].clone())
        self.tally = {
            k: (list(v) if isinstance(v, list) else v) for k, v in state["tally"].items()
        }
