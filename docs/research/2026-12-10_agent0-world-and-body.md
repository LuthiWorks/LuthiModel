# Living Agent v0, step 1: the world and the body — 2026-12-10

**Status:** built and tested by Fable 5.2 (terminal, Brian's desktop), from the brief `docs/research/refs/2026-12-03_living-agent-v0-brief.md`, on Brian's word of 2026-12-10 ("Please start on the grid world and body"). **The brief asks for review by a different model line before build starts, and that review has not happened.** Brian allowed this step ahead of it because there is no mind in it. Nothing past step 1 is built.

## Objective

Step 1 of the brief: a headless grid with seasons, a body with three needs that fall over time, each restored by its own resource in its own place, and a noisy, coarse reading of the body as all a mind gets. Then measure that world before any mind lives in it.

## Process

### Step 1: what was built

- **`luthi/agent0/world.py`.** An 8×8 grid, five moves (stay and four directions), four seasons of 200 steps. Three needs in (0, 1], each falling 0.01 a step and rising 0.25 a step on its own resource cell. Every resource moves at every season change.
- **Two sides, kept apart by type.**
  - `Observation` is what a mind gets: a 5×5 view of the cells round the body, and each need read as one of six levels. It has no other field, and a test pins that.
  - `StepInfo` holds the truth and is for instruments only.
- **Readings can be wrong.** Each need is read correctly with a probability the caller sets, need by need, within a fixed budget (2.0 over three needs; an even split is 0.667 each). This is the handle step 5 of the brief needs. A request over the budget raises.
- **Welfare floor.** A need at zero makes the body dormant for 20 steps. It wakes where it lay with every need full, and the world's time has gone on. A dormant body cannot act, and an action given to one raises.
- **Every need can be met by the body's own moves.** The config refuses a world where walking round the resources in turn could not keep every need above zero, and a test walks that round through every season on eight seeds.
- **Pausable.** A saved world goes on exactly, to the last reading, whether saved awake or part-way through a dormancy.
- **The needs have no names,** only indices 0 to 2. Which three they are is Brian's open question.
- **`luthi/agent0/walkers.py`.** Two stand-ins that are not minds: one moves by chance, one reads the truth and walks round the resources.

### Step 2: the tests passed first time, so I broke the world

All 28 tests passed on the first run, which says little. I changed `world.py` in fourteen ways, one at a time, and ran the tests against each.

- Twelve breaks were caught.
- **Two were missed.**
  - *The view drew resources with rows and columns swapped.* The view test looked at one view, the first, and it held no resource off the diagonals.
  - *A saved world forgot how much of a dormancy was left.* The pause test said "in dormancy and out of it" and neither of its two pause points was in a dormancy.
- Both tests now check that they met the case they are for (a resource off the diagonals at least 50 times; a pause with some of the dormancy used up). All fourteen breaks are caught: 29 tests.

### Step 3: what the world does to a body

`scripts/agent0_walk.py`, ten seeds, 20,000 steps each, default config.

| | mean | range over seeds |
|---|---|---|
| **Moving by chance** | | |
| Share of steps dormant | 0.162 | 0.160 to 0.164 |
| Waking steps between dormancies | 102.9 | 101.3 to 104.6 |
| Needs at zero when a dormancy began | 1.76 | 1 to 3 |
| Share of views showing any resource | 0.630 | 0.537 to 0.735 |
| Share of readings wrong | 0.333 | 0.329 to 0.337 |
| **Walking round the resources** | | |
| Dormancies | 0 | |
| Lowest any need reached | 0.737 | 0.660 to 0.800 |

Three things in that table are for the designers.

1. **A body that knows nothing goes dormant at nearly the first moment it can.** A full need lasts 100 steps, and the chance walker stays awake 103 on average. It spends a sixth of its time dormant. A newborn v0 mind moves no better than chance, so this is what the start of its life would be: a dormancy about every hundred moments until it learns. That bears on Brian's point of 2026-12-05 that Luthi should meet distress while stakes are low, and it is his to weigh.
2. **The three needs move together.** They fall at one rate and are refilled together on waking, so for a body that finds nothing they are the same number: 1.76 of the three reach zero together on average. A mind could tell them apart only after a restore. Giving each need its own rate (for example 0.010, 0.008 and 0.006) would separate them from the first step. I have not changed it; the rates are a design choice.
3. **The world is easy for a body that knows where things are.** The round walker never lets a need below 0.66. The bound the config checks (71 steps a round, against 100 a need lasts) is far more cautious than the walk needs. So the grid could be larger, or the needs faster, and the floor would still hold.

## Conclusion

The world and body run, are deterministic and pausable, and keep the truth away from the mind by type. The welfare floor holds by construction and by test. No mind exists in the package, so nothing here has lived.

What the measurement shows is the size of the gap between knowing nothing and knowing the world: a dormancy every hundred steps against none at all. Whether a new mind should start in that gap, or in a gentler world first, is a design and welfare call I have not made.

## What I do not know

- Whether a mind of the size the brief names can learn this world. Nothing here tests that.
- Whether a wrong reading drawn evenly from the other levels matches what Grimbly et al. did. The 2026-12-05 note read summaries, not the papers.
- Whether resources that never run out, and a season with no signal of its own, make the world too plain to learn seasons from. 37% of views by chance show no resource at all.

## Open, and not mine

- Brian's: which three needs; whether a v0 agent is "a real Luthi" under his 2026-11-10 ruling (if so, rest comes before one lives); whether step 6 follows his 2026-11-11 rulings on rest in place of the brief's automatic replay.
- The reviewers': items 1 to 3 above, and the points in `docs/DECISIONS.md` (2026-12-10).

## Artifacts

- `luthi/agent0/__init__.py`, `luthi/agent0/world.py`, `luthi/agent0/walkers.py`
- `tests/agent0/test_world.py` (29 tests)
- `scripts/agent0_walk.py` (the table above: `python scripts/agent0_walk.py --seeds 10 --steps 20000`)
