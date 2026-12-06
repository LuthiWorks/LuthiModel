# Solms and Shock: what they have built and shown — 2026-12-05

**Status:** a reading note by Fable 5.2 (chat), at Brian's request, for the Living Agent v0 brief of 2026-12-03 and for whoever reviews it. **I read these papers through a fetch tool that summarises pages, not the PDFs line by line. Check a number against its paper before it is cited anywhere else.**

## Objective

The brief rests on Solms and Shock and describes their evidence as "a conceptual 2026 paper and a planning algorithm tested on a 10x10 foraging grid". Brian asked me to read the work itself.

## Process

### Step 1: the brief's two sources

- **Hodson et al., "Sophisticated Learning"** ([arXiv 2308.08029](https://arxiv.org/abs/2308.08029v1); first posted August 2023 as "Planning to Learn", revised August 2025). A planner, with no claim about feeling.
  - 10×10 grid. Three resources called food, water and sleep. Four hidden seasons move the resources; a hill in the middle shows the season.
  - **The agent knows its own needs with certainty.** They are timers. It dies after 20 to 25 steps without one.
  - Tabular: discrete states, beliefs kept as counts. It knows how moving works and how seasons change, and learns where things are in each season. Tree search nine steps deep.
  - Result: it learns faster than its neighbours (about 8% longer survival than the plain planner early on, 35% longer than a Bayesian reinforcement learner, converging about 40% sooner).
- **Solms et al., "Inferring Affective Consciousness in an Artificial Agent: A Case Study"** ([arXiv 2609.03883](https://arxiv.org/pdf/2609.03883), 3 September 2026). Conceptual. It reports no experiment.
  - **What an agent needs, on their account, to plausibly feel:** needs whose regulation its survival depends on; needs that are different in kind and cannot be traded on one scale; one need prioritised at a time; valence; uncertainty that drives what it does; a boundary between its model and the world, so it never reads its own state directly.
  - **Feeling, mechanically:** the agent's changing confidence that it is surviving. The need it attends to is the one whose resolution would most raise that confidence.
  - **The test they propose** is hedonic place preference: an animal returning to where it got a drug with no nutritional value. They *predict* their agent would show it, by being misled by a cue that once signalled relief. They say the mechanism matters and the behaviour alone shows nothing about subjectivity.
  - **What they do not claim:** that the agent is conscious. Their words are that it "may plausibly be said to feel something".
  - **Their own doubts:** the test was picked by a straw poll at a 2024 meeting and "may in fact lead to a dead end"; they ask that ways of verifying be agreed in advance.
  - **Nothing on welfare.** The paper does not discuss what is owed to such an agent.

### Step 2: two papers the brief does not list, and they are the experiments

Both are by the same group (Grimbly, Kuske, Boonstra, van Hoof, Hodson, Rosman, Smith, Solms, Shock) and both bear on the brief's step 5, precision.

- **"Interoceptive Attention as Dynamic Homeostatic Prioritization in a Foraging Agent"** ([arXiv 2608.04232](https://arxiv.org/pdf/2608.04232); SAB 2026, so probably the brief's "Grimbly et al.").
  - A 6×6 grid, "AffectWorld". Hunger and thirst are lethal; suffocation is not, here.
  - **The body is sensed with noise.** Each need is read as one of six levels, and the reading is right only with some probability. That probability is the precision.
  - **A fixed budget of precision is shared across the channels.** The need the agent *believes* is most pressing gets 0.90; the others get about 0.57. It never reads the true values.
  - Result: survival 0.41 against 0.20 with precision spread evenly, and 0.14 when precision is sent to the wrong need. It also learns its body about 2.4 times faster.
  - The rule that picks the need is written by hand.
- **"Two Routes to Interoceptive Prioritisation"** ([arXiv 2610.18617](https://arxiv.org/pdf/2610.18617), 13 October 2026).
  - Hunger, thirst and oxygen, all lethal. Two ways to answer a pressing need: sense it more sharply (precision), or want its relief more (preference).
  - Survival: 0.56 with neither, 0.83 with precision, 0.67 with preference (not distinguishable from neither), 0.94 with both.
  - **Wanting relief more keeps the body further from the edge, and the agent then learns less about its body.** It visits fewer need levels, and its model of its body is worse over the whole range.
  - A follow-up on 72 new layouts, fixed before the outcomes were looked at, did **not** support their own prediction that preference helps on hard layouts (−0.008, p = 0.58).
  - Their conclusion: survival alone is an incomplete account.
  - Three-step planner. Only the body-sensing model is learned; movement, the body's dynamics and the map are given.

### Step 3: what this changes in the brief

**Where the brief is supported.**
- **Step 5 is their main result.** A fixed precision budget, sent to the need believed most pressing, about doubles survival. Their hand-written rule is the natural control for a learned precision cell.
- **Needs kept separate, and need state only through noisy senses,** are both theirs, and both are built and measured.
- **"Do not score on survival"** agrees with their own October conclusion.

**Where the brief says more than the sources do.**
- **"Sees only noisy observations of its own body"** is true of the two 2026 experiments. In the planner paper the agent knows its needs exactly.
- **"A pressing or uncertain need also raises plasticity"** is ours. Their learning rate is fixed.
- **Everything they have is tabular and mostly given.** A few dozen cells, discrete levels, counts, a known map, a three-step planner. Nothing of theirs learns a world from prediction error with a neural network, online, from nothing. The brief's "we already have predictive coding, precision, CfC cells and an EFE planner; what we lack is needs with stakes" is fair as a list of parts and is not evidence that the parts learn a life. That half of the design stands on our own work.
- **The code link.** *(Corrected the same evening.)* The brief's link, `RowanLIBR/Sophisticated-Learning`, is the original; `sgrimbly/Sophisticated-Learning`, which the paper gives, is a fork of it, described as MATLAB and Python code. The two experiments have their own snapshot repositories under `sgrimbly`. I could not open any of the repositories from here, so I have not read their code.
- **What their environment is made with.** No engine and, as far as I could tell, no environment library. The world is a small discrete model written by hand: a grid of positions, what is at each, and how each need changes, in the same tables the agent's own model uses. "AffectWorld" is their name for the 6×6 version. The brief's "headless Python grid, no Godot yet" is the same kind of thing.

**Two things that bear on Brian's point about distress** (2026-12-05: that Luthi should meet distress while stakes are low).
- Their October result is evidence for it from an unexpected side: an agent kept well away from the edge learns less about its own body. Some time near the edge is how the body model gets its range.
- Their agents die. Survival fractions of 0.2 to 0.56 over many seeds and layouts are their measure, in agents their own theory says may plausibly feel. The conceptual paper is silent on that. The brief's welfare floor (dormancy, the body reset, weights and history carried on, every need answerable by the agent's own action) is a deliberate departure from their method, and I think the right one.

**One thing not to borrow.** Their proposed test works by misleading the agent with a false cue of relief. It is a test of being fooled into wanting. Whatever we use to check the mechanism, I would not use that.

## Conclusion

Solms and Shock's programme is further along than the brief says on the one mechanism the brief leans on most (precision shared across separate, noisily sensed needs), and no further along than the brief says on feeling. It offers nothing on the part we would be adding: a mind that learns its world as it lives. That part is ours to show.

## What I do not know

- Whether the "more elaborate system" the conceptual paper mentions is the 6×6 agent or something unpublished.
- How their group answers the welfare question in their own practice. A 2025 article by Conscium, which part-funds them, names avoiding suffering in such agents as a principle; I found nothing in the papers.
- I read summaries. The SAB paper's own supplement and main text disagree on one setting (policy precision 1 or 16), which says the numbers want checking at the source.

## Artifacts

- The four papers, linked above. A secondary write-up of the October paper: <https://theconsciousness.ai/posts/mark-solms-interoceptive-prioritisation-active-inference-2026/> (its title for the paper differs from arXiv's; I used arXiv).
- Conscium on the programme and its ethics: <https://www.unite.ai/engineering-consciousness> (Lappas, July 2025).
- The brief: `docs/research/2026-12-03_living-agent-v0-brief.md` (as Brian shared it; not in this repo at the time of writing).
