"""The v0 world and body (``luthi/agent0/world.py``)."""

from __future__ import annotations

import dataclasses

import pytest
import torch

from luthi.agent0.walkers import RandomWalker, RoundWalker, walk
from luthi.agent0.world import (
    ACTIONS,
    EDGE,
    EMPTY,
    RESOURCE_BASE,
    Observation,
    World,
    WorldConfig,
)


def _same_obs(a, b) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return torch.equal(a.view, b.view) and torch.equal(a.body, b.body)


# -- what a mind gets ----------------------------------------------------


def test_observation_holds_no_true_value():
    """A mind gets a view and a reading, in integers, and nothing else."""
    assert [f.name for f in dataclasses.fields(Observation)] == ["view", "body"]
    world = World()
    obs, _ = world.first()
    c = world.config
    assert obs.view.shape == (c.view_width, c.view_width)
    assert obs.view.dtype == torch.long
    assert obs.body.shape == (c.n_needs,)
    assert obs.body.dtype == torch.long
    assert int(obs.body.min()) >= 0 and int(obs.body.max()) < c.levels


def test_view_shows_edges_and_resources_where_they_are():
    """Every cell of every view along a walk, against the truth."""
    world = World(WorldConfig(seed=3))
    walker = RoundWalker()
    obs, info = world.first()
    c = world.config
    r = c.view_radius
    off_axis = edges = 0
    for _ in range(400):
        row0, col0 = info.position
        cells = world.resource_cells()
        for dr in range(-r, r + 1):
            for dc in range(-r, r + 1):
                row, col = row0 + dr, col0 + dc
                seen = int(obs.view[dr + r, dc + r])
                if not (0 <= row < c.size and 0 <= col < c.size):
                    assert seen == EDGE
                    edges += 1
                elif (row, col) in cells:
                    assert seen == RESOURCE_BASE + cells.index((row, col))
                    # A resource off the diagonals tells rows from columns.
                    off_axis += 1 if abs(dr) != abs(dc) else 0
                else:
                    assert seen == EMPTY
        obs, info = world.step(walker.act(world))
    assert off_axis > 50 and edges > 50


def test_readings_are_wrong_at_the_rate_asked_for():
    """The reading is right with the precision given, need by need."""
    world = World(WorldConfig(seed=1))
    precision = (0.9, 0.55, 0.55)
    walker = RoundWalker()
    world.first(precision)
    for _ in range(6000):
        world.step(walker.act(world), precision)
    for i, p in enumerate(precision):
        right = 1 - world.tally["wrong_readings"][i] / world.tally["readings"][i]
        assert abs(right - p) < 0.03, (i, right, p)


def test_a_wrong_reading_is_never_the_true_level():
    world = World(WorldConfig(seed=2))
    walker = RandomWalker(0)
    world.first()
    wrong = 0
    for _ in range(2000):
        obs, info = world.step(None if world.dormant else walker.act(world))
        if obs is None:
            continue
        for i, ok in enumerate(info.reading_correct):
            assert (int(obs.body[i]) == info.true_levels[i]) == ok
            wrong += 0 if ok else 1
    assert wrong > 100  # the check above saw wrong readings, not only right ones


def test_precision_over_budget_or_out_of_range_raises():
    world = World()
    world.first()
    with pytest.raises(ValueError, match="over the budget"):
        world.step(0, (0.9, 0.9, 0.9))
    with pytest.raises(ValueError, match=r"1/levels"):
        world.step(0, (0.9, 0.9, 0.05))
    with pytest.raises(ValueError, match="entries"):
        world.step(0, (0.9, 0.9))
    with pytest.raises(ValueError, match="NaN"):
        world.step(0, (0.9, float("nan"), 0.5))


def test_what_the_mind_asks_for_does_not_move_the_world():
    """Spending precision differently changes readings and nothing else."""
    a, b = World(WorldConfig(seed=5)), World(WorldConfig(seed=5))
    wa, wb = RandomWalker(7), RandomWalker(7)
    a.first()
    b.first((0.9, 0.55, 0.55))
    for _ in range(1500):
        _, ia = a.step(None if a.dormant else wa.act(a))
        _, ib = b.step(None if b.dormant else wb.act(b), (0.9, 0.55, 0.55))
        assert (ia.position, ia.needs, ia.season, ia.dormant) == (
            ib.position, ib.needs, ib.season, ib.dormant
        )


# -- the body ------------------------------------------------------------


def test_needs_fall_each_step_and_rise_on_their_own_resource_only():
    world = World(WorldConfig(seed=4))
    walker = RoundWalker()
    _, before = world.first()
    c = world.config
    rose = [0] * c.n_needs
    for _ in range(150):
        _, info = world.step(walker.act(world))
        cells = world.resource_cells()
        for i in range(c.n_needs):
            on_it = cells[i] == info.position
            assert info.restored[i] == on_it
            if on_it:
                expect = min(1.0, before.needs[i] - c.decay[i] + c.restore)
                rose[i] += 1
            else:
                expect = before.needs[i] - c.decay[i]
            assert info.needs[i] == pytest.approx(expect, abs=1e-12)
        before = info
    assert all(n > 0 for n in rose)  # every need was seen rising


def test_walls_hold_and_a_bump_is_counted():
    world = World(WorldConfig(seed=0))
    world.first()
    for _ in range(world.config.size + 2):
        _, info = world.step(1)  # north
    assert info.position[0] == 0
    assert info.bumped
    assert world.tally["bumps"] >= 2


def test_unknown_or_missing_action_raises():
    world = World()
    world.first()
    for bad in (len(ACTIONS), -1, None, 1.0, True, "north"):
        with pytest.raises(ValueError):
            world.step(bad)


def test_step_before_first_and_first_twice_raise():
    world = World()
    with pytest.raises(RuntimeError, match="first"):
        world.step(0)
    world.first()
    with pytest.raises(RuntimeError, match="already"):
        world.first()


# -- the welfare floor ---------------------------------------------------


def test_bottoming_out_brings_dormancy_and_a_full_body_on_waking():
    world = World(WorldConfig(seed=0))
    world.first()
    c = world.config
    # Standing still, away from any resource, the needs run down together.
    assert world._pos not in set(cell for season in world.layouts for cell in season)
    info = None
    for _ in range(1000):
        obs, info = world.step(0)
        if info.dormant:
            break
    assert info.dormant and obs is None
    assert info.bottomed == (0, 1, 2)
    assert all(n == 0.0 for n in info.needs)
    where, when = info.position, info.t

    with pytest.raises(ValueError, match="dormant"):
        world.step(0)

    for k in range(c.dormancy_steps - 1):
        obs, info = world.step(None)
        assert obs is None and info.dormant and not info.woke
    obs, info = world.step(None)
    assert obs is not None and info.woke and not info.dormant
    assert info.needs == (1.0,) * c.n_needs
    assert info.position == where  # the body wakes where it lay
    assert info.t == when + c.dormancy_steps  # and the world's time went on
    assert world.tally["dormancies"] == [1, 1, 1]
    assert world.tally["dormant_steps"] == c.dormancy_steps


@pytest.mark.parametrize("seed", range(8))
def test_every_need_can_be_met_by_the_bodys_own_moves(seed):
    """Walking round the resources keeps every need above zero, through
    every season, with room to spare."""
    world = World(WorldConfig(seed=seed))
    steps = world.config.season_length * world.config.n_seasons * 3
    infos = walk(world, RoundWalker(), steps)
    assert world.tally["dormancies"] == [0, 0, 0]
    assert len({i.season for i in infos}) == world.config.n_seasons
    assert all(n > 0 for n in world.tally["restores"])
    lowest = min(min(i.needs) for i in infos)
    assert lowest > 0.25, lowest


def test_a_world_whose_needs_cannot_be_met_is_refused():
    with pytest.raises(ValueError, match="own moves"):
        WorldConfig(decay=(0.02, 0.02, 0.02)).validate()
    with pytest.raises(ValueError, match="season_length"):
        WorldConfig(season_length=50).validate()
    with pytest.raises(ValueError, match="restore"):
        WorldConfig(restore=0.005).validate()


def test_a_body_that_knows_nothing_does_go_dormant():
    """The world has stakes: chance alone does not meet the needs. Without
    this, the test above could pass in a world where nothing ever runs low."""
    world = World(WorldConfig(seed=0))
    walk(world, RandomWalker(0), 3000)
    assert sum(world.tally["dormancies"]) > 0


# -- seasons -------------------------------------------------------------


def test_every_resource_moves_at_every_season_change():
    for seed in range(20):
        world = World(WorldConfig(seed=seed))
        n = world.config.n_seasons
        for s in range(n):
            here, there = world.layouts[s], world.layouts[(s + 1) % n]
            assert len(set(here)) == len(here)
            assert all(a != b for a, b in zip(here, there))


def test_the_season_turns_on_time():
    world = World(WorldConfig(seed=0))
    c = world.config
    walker = RoundWalker()
    _, info = world.first()
    assert info.season == 0
    for _ in range(c.season_length * (c.n_seasons + 1)):
        _, info = world.step(walker.act(world))
        assert info.season == (info.t // c.season_length) % c.n_seasons
    assert info.season == 1 and info.t == c.season_length * (c.n_seasons + 1)


# -- pausing -------------------------------------------------------------


def test_same_seed_same_life_and_other_seed_another():
    def life(seed):
        world = World(WorldConfig(seed=seed))
        return [(i.position, i.needs) for i in walk(world, RandomWalker(1), 400)]

    assert life(0) == life(0)
    assert life(0) != life(1)


def _random_life_until(world, walker, want_dormant, at_least):
    """Step until the body is dormant (or awake) as asked, past ``at_least``."""
    world.first()
    for k in range(20000):
        world.step(None if world.dormant else walker.act(world))
        if k >= at_least and world.dormant == want_dormant:
            return
    raise AssertionError("the life never reached the state the test needs")


@pytest.mark.parametrize("pause_dormant", [False, True])
def test_a_paused_world_goes_on_exactly(pause_dormant):
    """Save part-way, awake or part-way through a dormancy, and the rest of
    the life is the same to the last reading."""
    a = World(WorldConfig(seed=6))
    walker = RandomWalker(3)
    _random_life_until(a, walker, pause_dormant, at_least=137)
    if pause_dormant:
        a.step(None)  # not the first dormant step: some of it is used up
        assert 0 < a._dormant_left < a.config.dormancy_steps
    saved = a.state_dict()
    gen_state = walker._gen.get_state()

    def rest(world):
        w = RandomWalker(0)
        w._gen.set_state(gen_state)
        out = []
        for _ in range(800):
            out.append(world.step(None if world.dormant else w.act(world)))
        return out

    first = rest(a)
    b = World(WorldConfig(seed=6))
    b.load_state_dict(saved)
    second = rest(b)

    # The stretch held waking, dormancy and a waking-up.
    assert any(i.dormant for _, i in first) and any(i.woke for _, i in first)
    for (oa, ia), (ob, ib) in zip(first, second):
        assert _same_obs(oa, ob)
        assert ia == ib
    assert a.state_dict()["tally"] == b.state_dict()["tally"]
    assert torch.equal(a.state_dict()["noise"], b.state_dict()["noise"])


def test_saving_does_not_share_state_with_the_world():
    world = World()
    world.first()
    saved = world.state_dict()
    for _ in range(50):
        world.step(0)
    assert saved["t"] == 0 and saved["tally"]["steps"] == 0
    assert saved["needs"] == [1.0, 1.0, 1.0]


def test_a_state_from_another_world_is_refused():
    saved = World(WorldConfig(seed=1)).state_dict()
    with pytest.raises(ValueError, match="different world"):
        World(WorldConfig(seed=2)).load_state_dict(saved)


def test_the_tally_adds_up():
    world = World(WorldConfig(seed=2))
    infos = walk(world, RandomWalker(5), 2500)
    t = world.tally
    assert t["steps"] == 2500 == t["awake_steps"] + t["dormant_steps"]
    sensed = sum(1 for i in infos if i.reading_correct is not None)
    assert t["readings"] == [sensed] * 3
    assert t["bumps"] == sum(1 for i in infos if i.bumped)
    for n in range(3):
        assert t["dormancies"][n] == sum(1 for i in infos if n in i.bottomed)
        assert t["restores"][n] == sum(1 for i in infos if i.restored[n])
        assert t["wrong_readings"][n] == sum(
            1 for i in infos if i.reading_correct is not None and not i.reading_correct[n]
        )
