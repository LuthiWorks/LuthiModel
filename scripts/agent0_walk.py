"""Measure the v0 world with the two stand-in walkers. No mind, no model.

Prints, over several seeds: how a body that moves by chance fares (how much
of its time it is dormant, how long it stays awake), and how much room a
body that walks round the resources has. Use it after changing any number in
``WorldConfig``.

    python scripts/agent0_walk.py --seeds 10 --steps 20000
"""

from __future__ import annotations

import argparse
import statistics as st

from luthi.agent0.walkers import RandomWalker, RoundWalker, walk
from luthi.agent0.world import RESOURCE_BASE, World, WorldConfig


def spread(xs) -> str:
    return f"mean {st.mean(xs):.3f}, range {min(xs):.3f} to {max(xs):.3f}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--steps", type=int, default=20000)
    args = ap.parse_args()

    base = WorldConfig()
    print(f"world: {base}")
    print(f"a full need lasts {1 / max(base.decay):.0f} steps; "
          f"one round of the resources takes at most {base.round_length}")
    print(f"{args.seeds} seeds, {args.steps} steps each\n")

    dormant_share, awake_runs, bump_share, first_low = [], [], [], []
    sees_any, round_lowest, round_dormancies, wrong = [], [], [], []
    for seed in range(args.seeds):
        world = World(WorldConfig(seed=seed))
        # walk() does not keep observations, so count views here.
        walker = RandomWalker(seed)
        obs, _ = world.first()
        seen = sensed = run = 0
        runs = []
        for _ in range(args.steps):
            obs, info = world.step(None if world.dormant else walker.act(world))
            if obs is not None:
                sensed += 1
                seen += int((obs.view >= RESOURCE_BASE).any())
            if info.bottomed:
                runs.append(run)
                first_low.append(len(info.bottomed))
                run = 0
            elif not info.dormant:
                run += 1
        t = world.tally
        dormant_share.append(t["dormant_steps"] / t["steps"])
        bump_share.append(t["bumps"] / t["awake_steps"])
        sees_any.append(seen / sensed)
        wrong.append(sum(t["wrong_readings"]) / sum(t["readings"]))
        if runs:
            awake_runs.append(st.mean(runs))

        world = World(WorldConfig(seed=seed))
        infos = walk(world, RoundWalker(), args.steps)
        round_lowest.append(min(min(i.needs) for i in infos))
        round_dormancies.append(sum(world.tally["dormancies"]))

    print("moving by chance:")
    print(f"  share of steps dormant:           {spread(dormant_share)}")
    print(f"  waking steps between dormancies:  {spread(awake_runs)}"
          f"  ({len(awake_runs)} of {args.seeds} seeds went dormant)")
    print(f"  needs at zero when dormancy began: {spread(first_low)}")
    print(f"  share of moves into a wall:       {spread(bump_share)}")
    print(f"  share of views with a resource:   {spread(sees_any)}")
    print(f"  share of readings wrong:          {spread(wrong)}")
    print("walking round the resources:")
    print(f"  dormancies:                       {sum(round_dormancies)} in all")
    print(f"  lowest any need reached:          {spread(round_lowest)}")


if __name__ == "__main__":
    main()
