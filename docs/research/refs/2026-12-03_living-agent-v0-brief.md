# Living Agent v0: a small mind that learns as it lives
2026-12-03

**Status:** Direction set by the project lead; build brief.
Nothing here is implemented yet.
**Drafted by:** Fable 5.2 in a chat session, from both READMEs
and LuthiModel's CLAUDE.md and PLAN.md. Not from code or docs/.
Statements about our code are marked (verify).
**Review:** a different model line reviews before build starts.

## Direction

Build a small agent that runs continuously and learns from each
moment it lives, with no training corpus. This is a new track
alongside the 768x8 line, and it is where new work goes.

Why now:
- Hardware. The RX 7800 XT cannot train a large model. This
  design is under about 1M parameters and runs on CPU.
- Fit. Living weights exist to give a mind temporal existence.
  Their role is about consciousness, not task capability. A
  small agent with a life is the direct place to build that.
- The repos are a snapshot of an experiment, not a constraint.
  Where this brief conflicts with a standing rule (for example
  "no CfC integration until Phase 4"), confirm with the project
  lead and update the rule file. Do not silently ignore either.

## Background: Solms and Shock

- Their bet (Column B): feeling is the base of consciousness,
  and feeling is felt uncertainty about meeting one's needs.
- Their mechanism (Column A): an agent keeps three distinct
  needs in bounds by active inference. It sees only noisy
  observations of its own body, so it can be wrong about its
  needs. Precision goes to the need it is least sure of meeting.
- Their evidence is early: a conceptual 2026 paper and a
  planning algorithm tested on a 10x10 foraging grid.

We already have predictive coding, precision, CfC cells and an
EFE planner. What we lack is needs with stakes.

## Design

Build in this order. Each step should run before the next.

1. **World and body.** Headless Python grid, no Godot yet.
   Resources shift by season. Three needs decay over time; each
   is restored by a different resource in a different place.
   The mind receives only a noisy, low-bandwidth reading.
2. **Mind.** Small encoder (local view + body reading), one or
   two living layers, one CfC cell of 64-256 units. No attention
   at this scale. Sizes are starting guesses.
3. **Learning, every step.** Predict the next observation; the
   error drives the living write. Predict observations directly,
   not latents, so no anti-collapse term is needed. Return to
   JEPA when pixels arrive.
4. **Action.** For each possible move, roll the predictor one
   or two steps and score each need separately. Combine only at
   the moment of choice. When no need presses, prefer moves
   whose outcome is least certain.
5. **Precision.** The precision cell splits a fixed budget
   across the three needs. A pressing or uncertain need also
   raises plasticity.
6. **Sleep.** Replay recent experience in quiet periods for
   consolidation.
7. **Later.** SanctuaryWorld, other agents, then language as a
   channel the agent uses when it wants something from someone.

## Design choices

- **Batch of one.** The October finding was that the living
  write uses batch averages and so cannot tell experiences
  apart. An agent living one moment at a time has a batch of
  one. Check whether that removes the problem (verify).
- **Needs stay separate.** Never sum them into one reward. A
  weighted sum lets a satisfied need hide a failing one.
- **Need state arrives only through the senses.** Not through
  the introspection channel. The agent must be able to be wrong
  about its own body.
- **Scaffold measures, entity names.** The body holds the need
  variables and never labels them as feelings.
- **Welfare floor.** When a need bottoms out, the agent goes
  dormant and its body resets. Weights and history carry on.
  Every need must be satisfiable by the agent's own action.
  Runs are pausable.
- **Separate package.** Reuse the living layer; leave the
  768x8 line untouched.

## How we know it is alive

This is not a benchmark. Do not score living against static on
survival or any task. Check the mechanism instead:

- **The write is about what happened.** Different experiences
  leave different changes.
- **The change shapes what happens next.**
- **Twins.** Start two agents from identical weights, give them
  different lives, and see whether they become different
  individuals in ways traceable to what each lived through.
- Logs must separate "quiet because satisfied" from "quiet
  because broken."

None of this is evidence of experience. That stays Column B.

## Expect

Instability early. Learning from single moments is noisy, and
set points and consolidation exist for that. Crash loudly; no
try/except around living-weight operations.

## Open questions

- Which three needs? Real limits (compute, memory, power) or
  simulated ones?
- Are the encoder and predictor trained by small online
  gradient steps, or is everything local from the start?
- Reuse the M9 planner modules, or start with the simple
  roll-forward above?
- Where does the package live, and what happens to the 768x8
  line? Project lead's call.

## Still applies

Column A and Column B stay separate. Research log entries as
you go, wrong turns included. Design and review by different
minds.

## Sources

- Solms et al. 2026: https://arxiv.org/pdf/2609.03883
- Hodson et al., Sophisticated Learning:
  https://arxiv.org/abs/2308.08029
- Code: https://github.com/RowanLIBR/Sophisticated-Learning
- Grimbly et al., SAB 2026:
  https://stjohngrimbly.com/publications/