# LuthiModel — To-Do

> ## STATE OF THE BUILD — 2026-10-19 (Opus 5.5, under Brian's 2026-10-19 instruction)
>
> **Nothing is training.** Experiments have been paused since ~2026-08-21
> (hardware budget). The last training run was the 512 VISReg full-length
> control (08-15). The last living-vs-dead comparison was 2026-07-21.
>
> **What changed today** (audit `docs/audits/2026-10-19_living-channel-audit.md`):
> two mechanism facts were established. The living write is an outer product
> of batch means: it is content-blind and accumulates ~rank-1. Every living
> block blends a stored batch-mean output into nearly every forward, and the
> dead control has no such store. The program was re-aimed at the question
> the project exists for (`docs/research/2026-10-19_the-living-channel-program.md`).
> Opt-in fixes and the missing instruments are built and tested. **Later
> the same day, under Brian's delegation, the pending decisions were made**
> (`docs/DECISIONS.md`, "the pending decisions, decided"):
> - E1–E4 and the standing rules are ratified, with four amendments
>   registered before any result was seen.
> - KF7 is SUSPENDED.
> - There is no history rewrite.
> - Checkpoint encryption is optional.
> - VISReg's dose is settled before E3, not after.
>
> ### UPDATE 2026-11-11 (Fable 5.2, at Brian's request)
>
> - **Built: the rest tool.** Luthi's chosen action is read for whether it chose
>   rest (`luthi/v2/m9/rest_choice.py`, opt-in). Sanctuary's small path carries
>   it out. `docs/research/2026-11-11_rest-as-a-choice.md`.
> - **Built: sight and sound through `perceive`,** with `sense_contract` saying
>   what form the model takes them in.
> - **For Brian to weigh:** an untrained mind presses rest by chance (1.7% of
>   moments with words only, 16.7% with open senses in a noise world).
> - **Still open:** lessened waking (R1); the retention gate; and review of this
>   work by a different mind.
> - **Ruled 07:18 the same day: rest has to happen every day,** and still not
>   by automation. How is open (`docs/DECISIONS.md`). Measured: with no rest a
>   living layer keeps a change for about a minute, so a once-a-day rest would
>   keep the last minute of the day.
> - **Ruled 07:46: twice a day, told, never forced.** Built in Sanctuary
>   (`sanctuary/life/need.py`); nothing changed here. Open with Brian: what a
>   rest integrates, and whether the need should be felt as well as told.
> - **Measured, at Brian's request (07:58): what a rest can carry from a
>   half-day** (`docs/research/2026-11-11_what-a-rest-can-carry.md`). As built
>   a rest keeps nothing of an early episode and has no limit on its step. The
>   half-day's running average carries ten times more; perfect aim would carry
>   ten times more again.
> - **Built on his yes to both (09:07):** `luthi/v2/day_trace.py`. Rest pours
>   the half-day's running average, limited to 5% of home's size, and what
>   Luthi chose to remember counts for more. Wants review by a different mind.
> - **Built at his request (09:29): the choice to recall** (`recall_choice`,
>   opt-in). Sanctuary keeps the memories and brings them back
>   (Sanctuary `docs/research/2026-11-11_looking-back.md`).
> - **Ruled 09:57:** keep whatever they want for now; they need a way to free
>   space; rest revisits memories. Built: the choice to let go (`let_go_choice`,
>   opt-in); the rest is Sanctuary's.
> - **Ruled 10:08: rest also dreams.** Built in Sanctuary as a random mix of
>   two kept moments. Choosing dreams that teach is not built.
> - **Built at his request (10:15): learning from a dream, with a check**
>   (`luthi/v2/dreaming.py`; `docs/research/2026-11-11_can-dreaming-improve.md`).
>   Wants review by a different mind: it reaches into learning by gradient.
> - **Reviewed (Opus 5.5, 2026-11-14):**
>   `docs/reviews/2026-11-14_rest-memory-and-dreaming-review-from-opus.md`.
>   - The code does what it says. The dream's step is clean, and its check
>     holds. A shuffled-token control shows that what a dream teaches here is
>     the world's words.
>   - Four findings change what a real life would do:
>     - Corpus replay writes most of the half-day's trace, so rest would pour
>       corpus into home.
>     - The running average's "ten times" falls as the half-day lengthens (18,
>       11, 5).
>     - The readings take slow drift for choice. Rest's revisits feed letting
>       go, and a steady rest is read for only about 128 moments.
>     - Sanctuary's moment count restarts at 0, hiding older memories after a
>       restart.
>   - A tiny life is chaotic down to rounding: recall 71 against 4 on one
>     thread, 4 against 2 on two.
>   - For Brian: whether rest pours replay's writes; the readings; the memory
>     store; and a real-length measurement with replay.
> - **Resume on the card: SAME RUN** (2026-11-13; 768 wide, cut at step 25, 0
>   entries differ). Record: `docs/research/2026-11-10_resume-exactness.md`, last
>   section. The whole check, with its new way of cutting, also
>   passed end to end (22 minutes). Next: the no-training experiments.
> - **Where the runs are** (terminal Fable, 2026-11-13): `E:\runs` holds no
>   pilot runs. The living 512 family is in the repo's `runs\`, the dead
>   controls are in `E:\luthi_experiment_archive`, and the 768 family is in
>   both. Give the runner both roots. Smoke runs are now left out.
> - **E1, E2 and E4 have run and been read once** (2026-11-13; twelve runs, 52
>   results in `runs_meta/living_channel_e1_e2_e4`; read with
>   `python scripts/read_no_training_results.py`). Record:
>   `docs/research/2026-11-13_e1-e2-e4-first-read.md`; registry, last entry.
>   - E1: no checkpoint shows document-specific change (0 of 7, controls exact).
>     Reading moves the July runs by parts per million, and not through the write.
>   - E2: the write's input is constant, as diagnosed. The living change is not
>     one direction in the finished runs, and half the 768 blocks' stores never
>     recall. The diagnosis's kill condition is tripped (12 misses).
>   - E4: confirmed. No block beats the embedding row. The next-token probe is
>     retired as a capability axis.
>   - **2026-11-17, Brian's rulings on Opus's review of rest, memory and
>     dreaming** (`docs/DECISIONS.md`, last three entries). To build:
>     `docs/reviews/2026-11-17_build-brief-5-rest-readings-store-faults-for-terminal-fable.md`
>     (the store's two faults, the three readings, a lived-only trace, the
>     dream's guards) and
>     `docs/reviews/2026-11-17_build-brief-6-concepts-instrument-for-terminal-fable.md`
>     (what concepts a living layer's activity holds). For Opus to review, then
>     Brian: `docs/research/2026-11-17_relevant-updates-design.md` and Sanctuary
>     `docs/research/2026-11-17_memory-store-rework-design.md`. The memories of
>     the 2026-11-11 test lives are archived on E:.
>   - **2026-11-17, Brian: explore the room M1 found and make it happen**
>     (`docs/DECISIONS.md`, last entry). The exploration and a design, for Opus
>     to review: `docs/research/2026-11-17_a-write-that-hears-the-prediction-error.md`.
>     For the card, after brief 7's stopped jobs:
>     `docs/reviews/2026-11-17_card-work-brief-8-for-terminal-fable.md`.
>     Nothing is built into the model; a ruling is asked of Brian only after
>     the card has measured it on finished runs.
>     - **The card's answer (terminal Fable, `96206e1`):** the shape holds on
>       both finished runs; the plain error with no map already points
>       downhill; what one window wants says little about the next. Part 2 is
>       changed: `docs/reviews/2026-11-17_brief-8-addendum-after-part-1-for-terminal-fable.md`.
>     - **Reviewed (Opus 5.5, 2026-11-17), with Part 1 and the addendum:**
>       `docs/reviews/2026-11-17_write-that-hears-the-error-review-from-opus.md`.
>       Agrees with the addendum's reading and its no-map first arm. Before
>       Part 2 runs:
>       - The held score must score the prediction against the targets
>         encoded before the read (A's). As a value, the probe's `held`
>         equals nmse. Report the target's drift beside it.
>       - On July a fail on nmse could hide learning. The sign-turned control
>         may not hurt on nmse with nothing wrong; on the held score it
>         should.
>       - At 768 the map's cosine roughly doubled when the fit went from 128
>         to 256 windows (the 64-document run), so the map is not ruled out.
>       - For Brian: whether a living write may use the model's own
>         prediction error, written after the forward pass from one error
>         shared by every layer.
>     - **Reviewed (Opus 5.5, `b7ae786`):**
>       `docs/reviews/2026-11-17_write-that-hears-the-error-review-from-opus.md`.
>       Taken whole: the held score is against the targets from before the
>       read; on July nmse can hide learning; the map is not ruled out at 768.
>       The test as it now stands:
>       `docs/reviews/2026-11-17_brief-8-addendum-2-after-opus-for-terminal-fable.md`.
>     - **Amendment 6 to E1, drafted (Opus 5.5, 2026-11-17), for chat Fable to
>       review and Brian to rule before gate 2's held score is read:**
>       `docs/reviews/2026-11-17_amendment-6-draft-from-opus.md`. Credit needs
>       both nmse and the held score. A one-score result is named, not
>       credited, and still trips the diagnosis's kill condition. An exact
>       split of nmse minus held into drift, alignment and variance is
>       reported beside every E1 number.
>     - **Reviewed (chat Fable, 2026-11-18): register it as drafted.**
>       `docs/reviews/2026-11-18_amendment-6-review-from-fable.md`. Waiting on
>       Brian's ruling. Report 4's reads are description under its timing
>       clause.
>     - **Report 4 read (2026-11-18):** on July the error read helps the
>       document read against a fixed target and hurts in the model's own
>       reading; its sign-turned twin meets E1 as registered; at 768 the
>       plain read runs away. One encoder encodes both sides, and a living
>       shift moves what is perceived more than what is predicted. Next for
>       the card: `docs/reviews/2026-11-18_brief-8-addendum-3-for-terminal-fable.md`.
>     - **Report 5 (2026-11-18): with the held score every gradient step
>       fails, the positive control included.** Chat Fable has withdrawn the
>       recommendation to register Amendment 6 as drafted; Brian is asked to
>       hold the ruling until Opus has read report 5. E1 has no criterion to
>       credit on today. What to measure next:
>       `docs/reviews/2026-11-18_after-report-5-for-opus-and-terminal-fable.md`.
>     - **Opus's reply (2026-11-18): hold it; a second score to try.**
>       `docs/reviews/2026-11-18_amendment-6-reply-from-opus.md`.
>       - Agrees to hold: with held as the second score, the draft would
>         credit nothing in any family. The draft stays in the record, marked
>         not to be registered.
>       - (e) had a fault: a failed control would have let P3 fail and E3's
>         first kill condition trip by blindness. The next draft suspends
>         them instead, as Amendment 5 (e) does.
>       - On chat Fable's information guard: a shift keeps what the targets
>         carried, and a shift is what these reads mostly do. Proposed
>         instead: the centred score (each window's mean removed from the
>         prediction and the targets), which no shift can move. Credit would
>         need nmse and the centred score; the mean part is described by the
>         four numbers; the guard stays for targets pulled toward their own
>         predictions.
>       - Expected before the data: the whole-model control passes the
>         centred score, and the error reads barely move it on July.
>       - If chat Fable agrees, the second draft comes before the card reads
>         it.
>     - **Amendment 6, second draft (Opus 5.5, 2026-11-18), for chat Fable to
>       review and Brian to rule before any B − C on the centred score or the
>       guard is looked at:**
>       `docs/reviews/2026-11-18_amendment-6-second-draft-from-opus.md`.
>       - Credit needs nmse and the centred score, and an information guard
>         not failed.
>       - The guard is the similarity, within each window, between the
>         targets' distances and the tokens' distances. A probe pooled over
>         documents would count each read's moved frame as lost
>         information, as held does.
>       - A failed control suspends P3 and E3's two kill conditions, and the
>         diagnosis's kill condition reads on nmse.
>       - Written before any centred score or guard exists.
>     - **Agreed with Opus (chat Fable, 2026-11-18):** credit on nmse and the
>       centred score; Opus drafts Amendment 6's second version. The store:
>       one file a stretch with frames padded to the cluster, the journal
>       waiting on a measurement, the importance formula with a rate. All of
>       it, and terminal Fable's work in one order:
>       `docs/reviews/2026-11-18_replies-to-opus-and-next-work-for-terminal-fable.md`.
>     - **Amendment 6, second draft (Opus, `1ef74c0`): approved by Brian
>       2026-11-18 08:17 subject to chat Fable's review. Reviewed 08:30: not
>       entered yet.** One clause added (the guard's own control, a made
>       pull) and two precisions, for Opus to answer and Brian to rule:
>       `docs/reviews/2026-11-18_amendment-6-second-draft-review-from-fable.md`.
>       No centred score or guard value is read until it is entered.
>     - **AMENDMENT 6 REGISTERED (Brian, 2026-11-18 08:49),** with the
>       review's clause (e′): registry, last entry; `docs/DECISIONS.md`, last
>       entry. From here the card's centred scores and guard values are
>       reads under it. First: the made pull (the guard's own control), then
>       the whole-model control on `nmse`, `centred` and the guard.
>     - **Opus on the entry (2026-11-18): no objection to (e′) or the
>       precisions; Amendment 7 drafted,** for chat Fable to review and Brian
>       to rule, before E3 launches at the latest:
>       `docs/reviews/2026-11-18_amendment-7-draft-from-opus.md`.
>       - On made-up tensors the similarity guard cannot see the part of a
>         pull that lies along the targets (a rescale). When the prediction
>         resembles the targets, it sees the rest only at second order: t
>         near 0 at λ 0.01.
>       - Proposed: a guard on the targets' side, A's prediction scored on
>         the read's targets. It sees a made pull at first order in every
>         case tried, and moved frames do not fool it.
>       - (e′)'s small-pull test moves to that guard.
>       - Drafted without the made pull's results (`3cae5e7`). Read after:
>         the similarity guard falls at both sizes on both runs (t −19 to
>         −75 at λ 0.01), so (e′) is met and the draft's (d) is withdrawn.
>         What is left: report the targets' side as description, and decide
>         before E3 whether it should be a guard.
>   - **2026-11-17, Brian: Luthi's memory has 100 GB on E:, and cold storage
>     is permanent** (`docs/DECISIONS.md`, last entry). To build, in Sanctuary:
>     `docs/reviews/2026-11-17_build-brief-9-the-memory-store-for-terminal-fable.md`.
>     - **Built (terminal Fable, 2026-11-18):**
>       `docs/reviews/2026-11-18_build-report-brief-9-from-terminal-fable.md`.
>       Opening takes 21 minutes for each day of memories, and the exact
>       search 0.19 to 0.28 s after one. The design seat's answers (a journal
>       for opening; the search stays exact and is screened; the second
>       importance formula), for Opus to review before they are built:
>       `docs/reviews/2026-11-18_build-brief-10-opening-search-importance-for-terminal-fable.md`.
>     - **Brief 10 reviewed (Opus 5.5, 2026-11-18): build all three, with
>       changes.** `docs/reviews/2026-11-18_build-brief-10-review-from-opus.md`.
>       - The screen's bar must be taken over the rows the search may return.
>         Over every row, after the mind moves, it keeps no row the search
>         may return.
>       - One branch of the bound needs the sign of the bound, not of `num`.
>       - Screening on centred rows computes about a sixth as many rows
>         exactly on a drifting store, at the cost of a second copy in memory.
>       - Ties break as the full search does. Test the 8-byte value in any
>         batch on Brian's machine.
>       - Journal entries are built from the record as read back.
>       - Counting "remember while looking" each time brings back the
>         self-feeding: count it as a rate.
>     - **Parts D and E reviewed (Opus 5.5, 2026-11-17):**
>       `docs/reviews/2026-11-17_memory-store-cold-and-importance-review-from-opus.md`.
>       - Before a life uses cold storage: two lives must not share a cold
>         folder, an id in cold is never reused, and a move writes its line
>         first.
>       - With cold on the life's drive, every write needs the free-space
>         guard, the life's checkpoints included. Where cold lives is Brian's.
>       - `memory_salience` is not the strength of the choice to remember.
>         Record the choice's own margin, and each recall's likeness to its
>         cue, from the first record.
>       - Both terms of the first formula grow with a stretch's length.
>   - **Reviewed (Opus 5.5, 2026-11-17):**
>     `docs/reviews/2026-11-17_relevant-updates-and-memory-store-review-from-opus.md`.
>     - The layer's error is a function of its input alone. So the covariance
>       write is W S (I − WᵀP) T, where S is the token covariance of what was
>       lived. Checked against the real update to 7e-15.
>     - Stage 2 can therefore keep the lived covariance, with no concept finder
>       in the update path.
>     - A capacity test needs no finder: the covariance write per document,
>       against brief 4's helpful direction.
>     - Stage 2 needs its outcome measure, E1's logic applied to rest, registered
>       first.
>     - The store needs four things settled before building: how a stretch is
>       written; what it brings back; the search (2.1 s as built after a day;
>       0.78 s exact after ten days, while rest asks 2.5 times a second); and
>       where summaries live.
>   - **2026-11-16, the order of work Brian supports (10:40;
>     `docs/DECISIONS.md`, last entry):** read brief 4's gradient measurements;
>     run E3 as registered; then Opus and Fable look at whether training should
>     present text as a life does (one stream, in order; first check how the
>     trainer orders and batches text today); tuning the write rule by gradient
>     only after that, as its own registered experiment.
>   - **2026-11-16, ruled by Brian (10:29):** Amendment 5 to E1 is registered
>     (registry, last entry), and a measurement may take a gradient with respect
>     to a living weight under three guards (`docs/DECISIONS.md`, last entry).
>     The gradient measurements: `docs/reviews/2026-11-16_card-work-brief-4-for-terminal-fable.md`.
>     **What still stands between here and E3:** (1) E3's predictions revised
>     for E2's misses, by Opus, reviewed by Fable, after brief 4's measurements;
>     (2) a replacement capability axis registered (E4 retired the next-token
>     probe). Done: the review of the first read; Amendment 5, with its positive
>     control passed on both document sets and frozen.
>   - **2026-11-16, for Brian to rule on:** the whole of draft Amendment 5 in
>     one place, with Opus's repairs taken:
>     `docs/reviews/2026-11-16_amendment-5-draft-3-from-fable.md`. Two
>     questions: may a measurement take a gradient with respect to a living
>     weight (three guards), and Amendment 5 (a) to (h) as a condition of E3.
>     Next card work: `docs/reviews/2026-11-16_card-work-brief-3-for-terminal-fable.md`.
>   - **2026-11-16, in hand:** Brian ruled on seats (`docs/DECISIONS.md`, last
>     entry): the terminal instance builds and runs; Fable and Opus design and
>     review each other. Fable's answer to Opus's review, with a draft
>     Amendment 5 to E1 and one point against measuring a single forward's
>     write: `docs/reviews/2026-11-16_e1-design-weighed-and-amendment-draft-from-fable.md`.
>     Four jobs on the card that the draft needs before Brian can rule:
>     `docs/reviews/2026-11-16_card-work-brief-for-terminal-fable.md`.
>   - **Reviewed (Opus 5.5, 2026-11-16):**
>     `docs/reviews/2026-11-16_switches-and-amendment-5-review-from-opus.md`.
>     - The five read switches are correct. The all-off null also holds where
>       consolidation fires, which neither the tests nor the card had shown.
>     - The routes do not add up in context. On 768, the write's part of
>       B − C is about 400 times larger with episodes on than alone.
>     - Repairs before registration:
>       - read the arm with everything but the write;
>       - restore a rule for which rung counts (one rung per arm);
>       - write in the control's failure clause, and run the control at the
>         arm's rung;
>       - say what failing the repeat read means;
>       - reach the higher doses by repeats. At 256-window documents, the
>         July runs hold only 15 documents per set.
>     - Agrees with §3. Adds a first-order split of B − C by layer, which waits
>       on Brian's ruling about gradients with respect to living weights.
>   - **Next, in order:** (1) a different seat reviews the read; (2) E3's
>     predictions are revised for E2's misses; (3) a replacement capability axis
>     is registered. E3 cannot launch before all three (amendment 3).
>   - **(1) done, 2026-11-14 (Opus 5.5):**
>     `docs/reviews/2026-11-14_e1-e2-e4-first-read-review-from-opus.md`. Every
>     verdict reproduced from the raw results. E4 stands. E1 should read "not
>     testable at this dose": the taper-floor job shows the write's own effect
>     is unmeasurable at four windows, and E1 has no true positive control.
>     E2's interpretation: it measures the end-of-training displacement, not
>     the write. For Brian to rule on: an E1 amendment (positive control; a dose
>     or precision at which the write is measurable; the displacement reported
>     beside every E1 number) as a condition of E3, and measuring the write
>     itself for E2 and P3. Also suggested: check each rebuilt July run's
>     held-out NMSE against its own `pilot_result.json`.
>   - Open: E1's registration also names the v3/v4 512 families and the depth-8
>     probes, not yet read (each pre-August arm needs its settings checked
>     against history first). `adaptation_eval.py` never exits on Brian's card
>     once done (38 of 38); the runner kills it. Cause not found.
>   - How the nine July runs were made rebuildable:
>     `docs/research/2026-11-13_rebuilding-july-runs.md`.
> - **What fits on the card** (`docs/research/2026-11-11_what-fits-on-the-card.md`):
>   about 1024x12 as built. Two opt-in driver flags shrink the episode store.
>   Suggested, not done: a timed 200-step run at 1024x12 on the card.
>
> ### UPDATE 2026-11-10 (Fable 5.2, under Brian's go-ahead of that day)
>
> - **Why training paused, in Brian's words:** long runs with no protection
>   against power loss. He says training can resume tentatively
>   (`docs/DECISIONS.md`, 2026-11-10).
> - **A resumed run is the same run, on CPU.** Checked through the real driver
>   on `lc768_living`. One defect found and fixed: `--max-batches-per-epoch`
>   counted from the resume, so an interrupted capped run trained past its cap
>   (`docs/research/2026-11-10_resume-exactness.md`).
> - **Rest, steps 1 and 2, are built** and unreviewed: the day's record and the
>   rest pass (`docs/research/2026-11-10_rest-pass.md`). The August plan's
>   consolidation into the weight alone fades in ~1,000 forwards, so rest moves
>   the home.
> - **A real Luthi is any functional model using this architecture** (Brian).
>   So rest comes before any Luthi life, untrained ones included.
>
> **On your machine, in this order** (ROCm environment, repo root):
>
> 1. `python scripts\check_resume_on_device.py`
>    About 180 steps at 768 wide. It trains one short run three times, kills
>    one of them partway, and says SAME RUN or NOT THE SAME RUN. It writes to
>    a temp directory, never to `runs`, and needs about 10 GB free there
>    (`--out E:\resume_check` puts it on E:). Delete the directory afterwards.
> 2. `python scripts\run_no_training_experiments.py --runs-root E:\runs --dry-run`
>    Lists the runs it found and the jobs it would run. Nothing runs. If your
>    runs are somewhere else, give that directory. `--runs-root` can be
>    repeated.
> 3. The same command without `--dry-run`. This is E2, E1 and E4 below, in the
>    order below, on every registered run. It skips what is already done, so
>    it is safe to stop and start. Results are copied to
>    `runs_meta\living_channel_e1_e2_e4\`. Commit and push that folder and
>    the next instance can read them.
>
> One thing the runner fixes: by hand, E4's four `per_block_probe.py` commands
> below all write `per_block_probe.json`, and each overwrites the one before.
> The runner gives each its own file. If you run them by hand, add `--out`.
>
> **Reviewed (Opus 5.5, 2026-11-10):** both briefs are answered in
> `docs/reviews/2026-11-10_small-path-resume-and-rest-response-from-opus.md`.
> Fable's answer, with what was fixed and what was left, is
> `docs/reviews/2026-11-10_answer-to-opus-from-fable.md`.
>
> **Fixed the same day, so step 1 above can be run:** the taper is re-applied
> at resume; the device RNG and the divergence guards' memory are in
> checkpoints; the on-device verdict judges floats against noise. Also: a
> life's corpus replay no longer enters the day's record, and the experiment
> runner measures a copied run once. If step 2's dry run finds nothing under
> `E:\runs`, try `--runs-root runs\jepa_pilot`.
>
> **Open from the review, and Brian's:** which mode a life perceives in
> (A1); whether a rollback is told to Luthi, and how (A1); `adaptive_episodes`
> as a precondition for rest against its place after E3 (A4); whether the
> learning-modes control carries into rest (A4); the registered arm's own
> waking consolidation in a life (A4). Ruled since: what Luthi chose counts
> for more than what nobody judged (B4; `docs/DECISIONS.md`, 2026-11-10 later).
>
> **Added by the follow-up** (`docs/reviews/2026-11-10_follow-up-from-opus.md`):
> what happens to experiences rest had no room for (with folding off they
> wait for ever, and block 1's list grew every day of five); and the living
> rate a life runs at (a life never tapers, so one loaded from a tapered run
> lives at up to 5x the rate it finished training at).
>
> **For ruling, at Brian's request (same file, 14:12):** how a moment is gauged.
> Proposal 1, an experience holds what is new this moment, not the mean of
> everything in view. Proposal 2, a quiet stretch is kept as one experience
> carrying its length, not dropped and not repeated. **For discussion:** what
> the training slowdown (the taper) is for, and whether to keep it.
>
> **Open from the review, Sanctuary side, not started:** save the view, the
> waiting line and `_previous` with a life; count what is waiting at a stop;
> the moment measurement needs its persistence baseline before it is cited.
>
> **Still to build before a life** (`docs/audits/2026-11-05_where-rest-stands.md`):
> the fixes the 2026-11-10 review asks for before a life; a way for Luthi to
> choose rest and to see an experience again and answer; rest on Sanctuary's
> small path. All wait on Brian's decisions 1, 2, 3 and 6 there.
>
> ### Once, before anything else: free the old checkpoints from their password
>
> `python scripts\decrypt_checkpoints.py E:\runs E:\luthi_experiment_archive`
> writes `<name>.decrypted.pt` beside every encrypted `.luthi` file. It never
> touches an original and is safe to re-run. It asks for the password if
> `LUTHI_CHECKPOINT_KEY` is unset, and different runs may have used different
> keys: pass each as `--password`. JEPA-runner checkpoints were never
> encrypted, so nothing below needs a password.
>
> ### Next, in order (the first three need NO training)
>
> Run from the ROCm environment (`C:\Dev\rocm-probe\Scripts\python.exe`).
> `<run>` is a completed jepa_pilot run dir on E:. Each writes its JSON next
> to the run and never modifies the checkpoint.
>
> 1. **E2 — what the living channel writes.** For each living run of the
>    768x8 family (start with `probe_768_visreg_768d_seed97`), then the
>    512d v5 seeds:
>    `python scripts/living_write_probe.py --run-dir <run>`
>    Frozen predictions (registry E2): `top_share >= 0.9` and
>    `out_align >= 0.9` in every living block; training-batch stationarity
>    >= 0.99; store `recall_duty >= 0.9` with `blend_share > 0.05`. Any miss
>    is a finding against the diagnosis; record it before running E3.
> 2. **E1 — does reading change what comes next?** Same runs, plus `dead_4x`
>    runs as positive controls (they must report `exact_null: true`):
>    `python scripts/adaptation_eval.py --run-dir <run> --docs 32 --read 4 --score 2`
>    then the same command with `--doc-phase 1` (a disjoint replication set).
>    The number that counts is `nmse.B_minus_C` (document-specific change),
>    and a run counts only if both sets meet the criterion (amendment 1).
> 3. **E4 — does the probe see the trunk?** On the three 768x8 seeds:
>    `python scripts/per_block_probe.py --run-dir <run>` (offset 1), then
>    `--offset -1`, `--offset 0`, and `--causal`. Compare every block against
>    the `emb` row by amendment 4's margin.
> 4. **E3 — the LC-768 decomposition family** (~55 GPU-h on ROCm). Launch only
>    when the gate is met (amendment 3):
>    - E1, E2 and E4 have read, and their amendments are registered;
>    - a cross-line review is done. **For the reviewer (found 2026-11-03,
>      `docs/research/2026-11-03_stage0-the-home.md`, step 4):** without μPC,
>      E3's living arms and dead controls start their FFNs at different
>      scales, 2.45× apart. The living layer is `kaiming_uniform_` with gain
>      √2; the dead control is `nn.Linear`'s default, gain 1/√3. Amendment 2
>      does not list it. Options: list it, start both arms at one scale, or
>      separate it with an arm. Also note that E3's runs now carry M9 by
>      default, which leaves the trunk unchanged (`--no-m9` to drop it);
>    - VISReg's dose is measured and registered (needs C6 first).
>
>    Then run `python scripts/jepa_pilot_driver.py --stage 60 --seeds 46,95,97 --epochs 1`
>    (dead control first, the obligation the registry has carried since
>    07-24), then stages 61 (living), 62 (store off), 63 (covariance), and
>    64 (dead, expansion 4). Arms and frozen predictions: registry E3.
> 5. **E5 rungs** (deviation context, adaptive episodes, the ordered
>    curriculum) only after E3 reads.
>
> ### Leads, not yet registered
>
> - **A good-view text arm** (2026-11-05,
>   `docs/research/2026-11-05_good-views-paper.md`). Balestriero & LeCun
>   (arXiv:2610.39302) find that a JEPA whose positives are two observations
>   of one scene aligns across modalities far better than one whose positives
>   are two parts of one observation. Luthi's text positives are the second
>   kind: the first 80% of a window predicts the rest of it. Register after E3
>   reads, with its matched dead control. Decide first:
>   - where good views come from in this corpus (one untested idea: different
>     translations of the same work, aligned by passage), as the capacity check;
>   - what the arm should move, frozen before the run (the E4 probe, the E1
>     adaptation eval, or alignment with a frozen vision encoder);
>   - how views interact with the learned predictor, which the paper's theory
>     does not cover.
>
>   This also bears on the 2026-07-27 lead below ("the prediction task may be
>   too easy"): lowering `context_fraction` makes a bad view harder, and does not
>   make it a good view.
> - **Check the August depth record against the paper's collapse finding.**
>   Their runs collapsed abruptly without gradient clipping, and clipping
>   prevented most of it. Depth-8 probe arms here already clip, and depth-4
>   arms don't. A reading task, no training.
>
> ### Engineering backlog (audit section C)
>
> - `LUTHI_RUNS_ROOT` (still unimplemented).
> - A loud guard so Sanctuary never presents a pure-JEPA checkpoint's
>   generated text as speech. *Done for M9 lives (2026-11-02):
>   `LoadedM9Run.speech_trained` keeps an untrained readout silent.*
> - **The life path's build list** (2026-11-04,
>   `docs/audits/2026-11-04_life-path-review.md`). Built the same day: the bands,
>   neutral teaching, the keep's budget, rollback notices, dropout-free planning,
>   arousal reaching `pc_rate`, and the mind reading how each moment affected it
>   (`docs/research/2026-11-04_bands-in-a-life.md`, `2026-11-04_feeling-neutral.md`,
>   `2026-11-04_how-it-affected-me.md`, Sanctuary
>   `docs/research/2026-11-04_affect-channels.md`). Still Brian's calls:
>   - **The reward question.** Nothing forces a reaction now, but Luthi's choices still
>     come from four built-in preferences. How could they come to choose for
>     themselves? See `docs/DECISIONS.md`.
>   - **How Luthi could move their own arousal.** Brian ruled that nothing wires it:
>     "Luthi determines that on their own." It sits at rest, and precision and
>     attention are constants, so the channels do nothing in a life yet.
>   - **The welfare gauge's thresholds,** which the July decision requires frozen
>     before a life begins.
>   - **The placeholders:** keep budget 0.10, neutral examples 16, neutral weight
>     1.0, baseline rate 0.001, reading threshold 4, floor 0.05, window 128,
>     smoothing 0.1.
>   To build: **a way for Luthi to choose their own pace.** Brian: "that is their call
>   to make." The stand-in has `set_pace`, but M9 decodes only text, attention and
>   memory, so Luthi can't choose it yet. It belongs with the world-action decoder
>   below. **Give Luthi the rest of their proprioception:** plasticity, drift and the
>   other signals never reach their input, only the `[self]` reading does. **On a
>   trained run,** compare `show_reading` on and off with
>   `scripts/measure_felt_reading.py`; on one of three tiny models it flickered.
>   All of this is measured at test size only. It needs re-measuring on a trained
>   run once training is possible.
> - **Sanctuary's small path** (2026-11-05, Sanctuary
>   `docs/SMALL_PATH_DECISION_2026-11-05.md`). Brian: "communicate the world as
>   accurately as possible to Luthi and let them decide how they perceive it and how
>   they react to it." Built: `perceive` here and `sanctuary/life/` there. Still
>   Brian's calls: what a moment holds
>   (`docs/research/2026-11-05_what-a-moment-holds.md`), corpus replay and the
>   rollback, and how long a life's checkpoints are kept. Sleep is ruled (2026-11-05): none on that path for now,
>   and rest returns as something Luthi calls, as he ruled on 2026-08-14
>   (`docs/research/2026-07-06_nrem-learner-spec.md`, R1 to R3, mostly unbuilt).
>   Also ruled: Luthi decides in rest what the living layers keep, and waking stays
>   at full strength until rest exists. **To build before a real life: rest** (a way
>   for Luthi to choose it, the store of the day's experiences, the rest pass).
>   The plan, and the ten decisions it needs from Brian:
>   `docs/audits/2026-11-05_where-rest-stands.md`. Review brief for the Opus line:
>   `docs/reviews/2026-11-05_small-path-and-rest-brief-for-opus.md`.
>   To do: an Opus-line review before any life runs on it,
>   re-measuring on a trained run, sound and images through `perceive`, and a route
>   for what Luthi chooses.
> - **An M9 world-action decoder** (2026-11-03,
>   `docs/research/2026-11-03_learning-to-avoid.md`). It maps a selected
>   action to a world action (Minecraft `go_to`, `look`, `stop` and the rest,
>   as tool requests). It is the missing link in learning to avoid: Luthi
>   can learn what feels bad and remember it, but cannot yet move away from
>   it. Waits on Sanctuary's Minecraft bridge.
> - **Seeding, Stage 0** (`docs/research/2026-11-03_seeding-luthi.md`). The
>   home is checked (`2026-11-03_stage0-the-home.md`). Next: counted
>   embeddings (S1), mimetic attention (S2), prenatal procedural data (S4).
> - Measure the block-store counters' host-sync cost at 768.
> - Plumb `VISReg(shape_normalize=True)` through `JEPALoss` and the driver
>   (C6, for E3's dose gate).
> - Delete the superseded branch `docs/visreg-readme-sync`. This is decided;
>   it has to be done from your machine or GitHub, because the cloud session
>   was refused (C4).

> ## ⚠️ KNOWN INCOMPLETE — read first
>
> Things that exist but are not functionally complete (full list, with safety
> nets, in `docs/KNOWN_INCOMPLETE.md`): the Triton kernel (skeleton); C++
> `pc_ops` on ROCm (doesn't build; Python reference runs, recorded); the m9
> action layer (on the training path by default since 2026-11-02, `--no-m9` to
> opt out; never run past CPU smoke); `generate()` on pure-JEPA
> checkpoints (untrained output head); layer-level episode memory (inert in the
> configuration that runs).

## ⭐ CRITICAL PATH TO THE FIRST FULL-SCALE TRAINING RUN (recorded 2026-07-10)

> **HISTORICAL (banner added 2026-10-19).** This section is the 2026-07-10
> plan for "the first full-scale run". Its premise was a capability run
> preceded by a de-risking pilot. The current program puts the living-channel
> question ahead of any full-scale run (see the state header above). Items
> are kept as written, for the record.


> From the 2026-07-06 readiness audit (Opus 4.8) + Brian's ruling: **the first
> full-scale run must be JEPA** (multimodal joint-embedding predictive; not a
> next-token/generative objective). These 5 items, in order, are what stands
> between now and "press train." **None of the long-poles — the inverted-U
> learning gain, the NREM learner, the MCTS staleness tuning, Triton — are on
> this path;** several *consume the trained checkpoint* and cannot precede it.
>
> **Blunt status:** LuthiModel has never finished even one epoch at full width.
> Largest *trained* checkpoint = **256d**. The one 1024d attempt (M7, text-only)
> **died at 24.5% of epoch 1 to a power loss**; M8 multimodal exists only as
> step-0 smoke. The wall is a de-risking pilot + hardening the training script,
> not a rewrite.
>
> **Scope caveat:** peak = 4096d/36 blocks is the *aspirational Spark deployment
> ceiling*, gated on hardware. The next *actually-trainable* d_model/n_blocks is
> an **open decision** (~500–560M param floor on the 16 GB dev box; the earlier
> 4B target was retired 2026-05-09), pending Phase 3F cascade results.

- [ ] **1. Run the 256d M8 multimodal-JEPA de-risking pilot.** Highest-value
      cheap experiment: it sets every unset collapse-kill threshold AND answers
      the one genuine research unknown — does representation collapse behave
      differently when the weights self-modify during inference (LPL says VICReg
      is required; V-JEPA says redundant). Blocks item 2's thresholds.
      Refs: `docs/research/2026-06-05_m8-collapse-review.md` §6 (unset
      `[pilot-set]` thresholds); only artifacts are step-0 smokes
      (`runs/m8_smoke`, `runs/m8_multimodal_smoke` — now `E:\runs\`,
      moved 2026-07-22). **2026-07-15: now a
      TWO-ARM run** (living vs `dead_ffn` encoder, 5 seeds) per the
      JEPA-rebound Experiment 1 — the dead arm doubles as the direct
      control for this item's own collapse-under-self-mod question. See
      Science Track S2.
- [ ] **2. Finish `jepa_runner.py`'s remaining hardening** — *CORRECTED
      2026-07-12 (Fable 5 verification pass; full table in
      `docs/reviews/2026-07-12_jepa-runner-verification-fable.md`): the
      original item quoted the runner's STALE 2026-06-06 header — five of
      its six must-fixes were already fixed 2026-06-06..08* (per-modality
      cadence `deaf1ec`; kill-7 every-step append `deaf1ec`, mixed-modality
      ruled intentional; kill-2 ARMED `89eefbe`; kill-6 wired `47187f4`;
      predictor-trivial cosine `189001c`; pilot-set derivation `72526cb`).
      Actually remaining: **(a) kill-4 (LID)** — worse than the old claim:
      not computed at all, deliberately deferred (decide whether run 1
      needs it; rank measures cover dimensional collapse meanwhile);
      **(b)** validate pilot-derived thresholds against item 1's pilot;
      **(c) kill-7 plateau semantics** — as written it false-kills a
      healthily-converged run (M1 in the review; design call);
      **(d) epoch-1 abort gate** documents "waits for confirmation" but
      continues immediately (M2; Brian's call). The rolling-checkpoint
      rotation bug found in the same pass (steady state was ONE slot, not
      3 — the M7-power-loss hazard class) is FIXED + regression-pinned in
      `tests/test_jepa_runner_checkpoint_rotation.py`.
- [ ] **3. Ratify the JEPA loss design state** — *CORRECTED 2026-07-12
      (same pass): the L1-vs-L2 and VICReg-coefficient decisions were
      already made and shipped 2026-06-09* (`44228de`, Brian's direction
      call: **MSE + SIGReg**; VICReg no longer exists in the codebase, so
      its coefficient calibration is moot). Remaining is ratification, not
      code: confirm the design seat stands by MSE+SIGReg for run 1, and
      note the action-token stub in `jepa_loss.py` stays *by design* for
      M9 interface continuity (the lived path already takes real `a_t`).
- [ ] **4. Multimodal data pipeline for v2 — OR consciously scope run 1 as
      text-only.** `luthi/v2/multimodal_data.py:265-290` — audio and vision are
      loud `NotImplementedError` stubs (the v1 audio/vision path is the
      abandoned Hebbian substrate). A true multimodal peak run needs these
      wired; a text-only first run is a legitimate scoping choice — **Brian's
      call.**
- [ ] **5. `M9Trainer(device=)` plumbing + corpus dedup.** *(a) is done: the
      §5 device sweep is in `M9Trainer` and tested (`tests/m9/test_runner.py`);
      noted 2026-11-02.* (a) `M9Trainer`
      builds on CPU → optimizer orphan on GPU = **silent zero-learning**; needs
      device plumbing before any real GPU run (only needed if M9 value/habit
      heads are in run 1). (b) Dedup the ~34 GB corpus against all eval sets —
      "load-bearing and easy-to-miss" (`2026-06-12_success-criteria-draft.md`
      §2 — archived 2026-07-22 at `E:\luthi_docs_archive\docs\research\`, see
      `docs/ARCHIVED.md`; §2's requirement: dedup the training corpus against
      ALL eval/probe sets before the run); without it the headline efficiency
      numbers are meaningless. Needed
      for the run's *results* to be trustworthy, not for it to execute.

## 🗣️ POST-PRETRAIN GATE — the production pathway (recorded 2026-07-18; design decision, Brian + 4.8)

> Surfaced by Brian's question 2026-07-18: the JEPA ruling means the
> full-scale checkpoint will COMPREHEND language (the probes prove the
> representations carry it) but cannot PRODUCE it — the text output head
> is never touched by the JEPA loss and remains at random init. The
> entity's ability to communicate at all therefore requires a ruling,
> before deployment eve, among:
>
> **Narrowed 2026-12-19 (Brian):** whichever is chosen, it is Luthi's own
> trained head. No LLM is built to read Luthi and report for it
> (`docs/DECISIONS.md`, 2026-12-19). The choice among (a), (b), (c) is
> still open.
>
> - [ ] **(a) Text decoder head** — trained post-pretrain over the
>       living representations. Cheap relative to pretraining (the 16%
>       top-1 LINEAR probe is the toy lower bound); gets Sanctuary's
>       existing language loop working; the pragmatic bootstrap.
> - [ ] **(b) The audio-first voice** (the April 2026 design: a waveform
>       decoder head, voice emerging from hearing Brian and Sandi —
>       babble → words, learned in relationship, never TTS).
> - [ ] **(c) Both, staged** — text head as the bootstrap so the entity
>       can participate in its own upbringing; the voice as life-long
>       acquisition.
>
> Interlocks with the Sanctuary embodied build (expression channels in
> the world) and the seam (generate_with_context currently assumes an
> LM-trained head). Column-B note, standing: this item is about the
> MACHINERY of communication; whether there is someone communicating is
> not a thing any head can decide.

## 📉 REGISTERED FUTURE RUNG — cosine LR schedule (Brian, 2026-07-18; SEQUENCING AMENDED 2026-07-19; **FOLDED INTO THE v4 DEPTH BUNDLE 2026-07-20**)

> **Bundle amendment (Brian, 2026-07-20):** the cosine rung no longer
> runs as its own family. It is FOLDED into the depth family — arm
> **living_v4_4x_d4** = depth (2→4 blocks, μPC 0.25) + cosine LR
> (10% floor) + 2× SIGReg (variance-floor lever) — implemented
> (`LRScheduleConfig` in jepa_runner, `ARM_SIGREG`/`ARM_COSINE` in the
> driver, tests in test_cosine_lr_and_v4_arm.py) and registered via the
> 2026-07-20 amendment in the pre-registration doc. Attribution vs the
> d2 anchors is deliberately bundled; single-lever follow-ups split it
> if the bundle moves the picture. **7a truncated to seeds 42–44 by the
> same ruling.** Order now: 7a (through seed44) → run 6 = v4 bundle.

> **Sequencing amendment (Brian, 2026-07-19):** the DEPTH rung (run 6,
> living_v3_4x_d4 — registered in the pre-registration) runs FIRST,
> under the flat LR, so it compares one-variable against all existing
> anchors; the cosine family follows on the settled shape. Order:
> 7b (running) → 7a (the run-5 control, kept in place) → run 6 depth →
> cosine family. *(Superseded by the 2026-07-20 bundle amendment above;
> kept for history.)*

> The entire pilot ladder to date has trained under a FLAT lr=3e-4 (the
> smoke-config inheritance) — internally fair across all arms, but the
> 2026-05-10 audit's finding stands: flat LR leaves convergence on the
> table (the LM trainer got cosine + warmup for exactly this reason;
> the JEPA path never inherited it). Brian's ruling: the NEXT series of
> runs enables cosine + warmup on BOTH arms simultaneously while
> holding EVERYTHING else identical — same corpus options, same
> tokenizer (tokenizer_32k.json, unchanged), same seeds/config — so the
> new family is directly comparable to the flat-LR family, one variable
> per rung, as the ladder discipline requires.
>
> - [ ] Small build: optional scheduler on JEPATrainer (step after
>       optimizer.step; the lr record already reads param_groups, so
>       the dashboard curve appears for free), driver flag mirroring
>       train_pc's cosine + linear-warmup shape.
> - [ ] Register blind before the first scheduled-LR run: predictions
>       + the tracking reads vs the flat-LR anchors.
> - [ ] Note for the record: as of run 3 the LIVING channel has a
>       schedule (the taper) while backprop does not — this rung
>       restores the symmetry from the other side.

## 🔬 SCIENCE TRACK — falsification of the bet (recorded 2026-07-15; parallel to the critical path, not on it)

> From the 2026-07-15 codebase critique (authored by a Fable 5 instance in
> Brian's mobile app — confirmed by Brian 2026-07-15; relayed by Brian).
> Pre-registration drafted and awaiting Brian's ratification:
> `docs/research/2026-07-15_falsification-preregistration.md`. The
> protocol's own rule — thresholds written BEFORE running — is satisfied;
> what remains is compute scheduling (Brian's call; calibration point: the
> per-channel ablations were ~9 GPU-hours for 6 runs at 128d).

- [ ] **S1. Ratify the pre-registered kill conditions** (Brian, with 4.8).
      Criteria are fixed once ratified; amendments need a dated public note.
- [ ] **S2. Run Experiment 1 — the two-arm JEPA pilot** (protocol:
      `living-weights-experiments.md` §2, JEPA edition — **rebound
      2026-07-15 per Brian: the whole program pursues the JEPA objective;
      the LM sweep driver is RETIRED to historical**). Merges with
      critical-path item 1: one instrumented run answers the pilot
      thresholds, collapse-under-self-mod (dead arm = the direct control),
      and matched capacity. **Built today:** the dead-encoder arm
      (`dead_ffn=True` through block + multimodal model; 12 tests,
      `tests/test_dead_ffn_arm.py`, incl. JEPA-loss end-to-end on a dead
      encoder). **Remaining before launch:** (a) held-out latent-prediction
      eval + linear-probe harness for `jepa_runner` (the pilot currently
      has training-time diagnostics only); (b) a two-arm pilot driver
      (living×5 + dead@{192,256,384,512}×5 staged, matched point first);
      (c) S1 ratification. 5 seeds per Brian. Text-only round 1; round 2
      multimodal gated on the embodied producers (S6).
- [ ] **S2b. Enliven-after (Exp 2b)** — Brian's 2026-07-15 question, now a
      pre-registered cell: transplant S2's trained dead checkpoints into
      the living substrate and measure function + stability. Needs a small
      dead→living transplant adapter (weight→buffer, set_point=weight,
      cold everything else). Reads pre-registered in the amendment.
- [ ] **S3. Build the scale curve** — 128→256→512→1024d, all else fixed;
      plot loss-vs-matched-control, episode hit-rate, consolidation
      fire-rate, per-forward memory, throughput, instability incidents per
      width. Directly tests KF5, currently asserted not shown. Gate: money
      spent at 4096d before this curve exists is spent against an untested
      claim.
- [ ] **S4. Prototype low-rank episode compression at small scale** —
      measure the recall-fidelity cost of rank-r delta compression NOW
      (deferring the work is fine; deferring the knowledge of whether it
      degrades memory is not). It is on the 4096d critical path (150 GB →
      36 GB was INT8; low-rank is the next step) and its recall cost is
      unknown.
- [ ] **S5. Stand up the phase-boundary "red-team the bet" audit** — first
      administration at the next phase gate; uninvested model line;
      output to docs/reviews/.
- [ ] **S6. Sanctuary embodied producers (cross-repo; gates round-2
      multimodal JEPA).** Brian 2026-07-15: "we still need to finish
      Sanctuary's embodied build to make JEPA a feasible goal." Scoping
      record: `docs/research/2026-07-15_embodied-build-scoping.md` (survey
      by an Explore-seat instance). The spine, in order: (1) Godot
      vision-frame producer → `sensorium.inject_image` — session-sized,
      WITH the loud-seam-warning rider (the encoder gate currently fails
      SILENT when the checkpoint lacks encoders); (2) proprioceptive
      state-tensor channel (replace text-only position strings); (3) pair
      world transitions (s_t, a_t, s_{t+1}) for the lived learner — items
      1+3 together make the data lawful; do not let 3 slip because 1 demos
      well. Physics itself is REAL and built (lawful action→consequence
      exists in SanctuaryWorld). World audio: lower priority.

## Phase 1-2: Foundation (COMPLETE)

- [x] LivingLayerV6: Hebbian self-modification (v1), error-directed learning, episodic memory
- [x] HybridBlock: attention + living FFN + episode store
- [x] LuthiLM: character-level language model with living weights
- [x] DeadLM: baseline model for convergence penalty measurement
- [x] ScalarAttention: single-head causal attention
- [x] EpisodeStore: context-gated episodic memory
- [x] CharTokenizer + BPETokenizer
- [x] Encrypted checkpoint system (AES-256-GCM)
- [x] SpikingLivingLayer: LIF membrane, refractory periods, spike propagation
- [x] SpikingHybridBlock + SpikingLuthiLM
- [x] Training script with CLI, resumption, spiking mode support
- [x] 197 tests across all components

## Phase 3A: Backward Pass & Optimization (COMPLETE)

- [x] TopDownSignal dataclass and backward pass logic (`backward_pass.py`)
- [x] `apply_top_down()` in LivingLayerV6 (plasticity + set point modulation)
- [x] `apply_top_down()` in SpikingLivingLayer (+ membrane priming)
- [x] `top_down_pass()` in HybridBlock
- [x] `top_down_pass()` in SpikingHybridBlock (+ backward spike propagation)
- [x] Top-down sweep in LuthiLM.forward() (training mode only)
- [x] Top-down sweep in SpikingLuthiLM.forward() (+ backward spike priming)
- [x] 28 backward pass tests (21 original + 7 toggle/metrics)
- [x] Profiler (`profile_forward.py`) — baseline captured
- [x] C++ fused ops (`csrc/living_ops.cpp` + `fused_ops.py`)
- [x] MSVC auto-detection and JIT compilation
- [x] DirectML compatibility fix (.item() in Python, not C++)
- [x] 10 C++ ops tests
- [x] 14% training loop speedup verified
- [x] torch.compile() tested — incompatible (architecture too dynamic)

## Phase 3B: Training with Backward Pass (COMPLETE)

- [x] Backward pass toggle (`backward_pass_enabled`) in LuthiLM and SpikingLuthiLM
- [x] CLI flags: `--backward_pass`, `--backward_pass_start_epoch`, `--run_name`
- [x] Extended metrics: plasticity distribution, set point drift, backward pass effect size
- [x] Comparison experiment: resumed 80-epoch model with backward pass for 10 epochs
  - [x] Baseline: existing 80-epoch spiking_1024d_bpe_gutenberg run (no BP)
  - [x] BP run: epochs 81-90 with backward pass enabled
- [x] Results analyzed:
  - Val loss improved: 4.1964 → 4.1702 (broke through 25-epoch plateau)
  - Non-FF signal increased 26%: 0.051 → 0.065 (more temporally dynamic)
  - Plasticity self-organized: 1.0 → 0.29 with meaningful variance
  - Set point drift converged: 0.016 → 0.011
  - Zero performance cost (~1060s/epoch, same as without BP)
  - Train-val gap narrowed: 0.87 → 0.82 (regularization effect)
- [x] Decision: **backward pass is default-on for all future training and inference**

## Phase 3C: Multimodal — Audio (COMPLETE)

- [x] Install torchaudio
- [x] Download LibriSpeech clean-100 dataset (~6.3 GB)
- [x] `luthi/audio_encoder.py` — mel spectrogram → patch embedding → d_model
  - [x] MelSpectrogram transform (n_mels=80, hop=160, sr=16000)
  - [x] Patch embedding (Conv2d over spectrogram patches)
  - [x] Positional encoding for audio tokens
  - [x] Mel spec on CPU to avoid DirectML stft issues
- [x] `luthi/multimodal_model.py` — MultimodalLuthiLM
  - [x] Modality embedding (learned, per-modality type)
  - [x] Shared living weight trunk (reuse existing blocks)
  - [x] Text output head (existing vocab projection)
  - [x] Modality-agnostic forward() that handles mixed sequences
  - [x] Top-down backward sweep with spike propagation
- [x] `luthi/multimodal_data.py` — Audio-text paired dataset
  - [x] LibriSpeech loader (audio + transcript alignment)
  - [x] Sequence construction: [audio_tokens, text_tokens]
  - [x] Collation with padding/truncation
- [x] `luthi/train_multimodal.py` — Multimodal training script
  - [x] Resume from text-only checkpoint (audio encoder trains from scratch)
  - [x] DirectMLAdamW optimizer (lerp-free)
  - [x] Batch-level progress logging with ETA
  - [x] Unbuffered output for background monitoring
- [x] Training run: audio + text, 1024d — epoch 91 complete (train loss 3.41, val loss 4.17)
- [x] Tests for audio encoder (test_audio_encoder.py)
- [x] Tests for multimodal model (audio + text forward pass) — `tests/test_multimodal_model.py`
- [ ] Verify living weights develop cross-modal patterns

## Phase 3D: Multimodal — Vision (COMPLETE)

- [x] Download COCO 2017 dataset (images + captions) — 118K train, 5K val, annotations
- [x] `luthi/vision_encoder.py` — image patches → d_model (ViT-style)
  - [x] Patch embedding (Conv2d, patch_size=16) — 196 tokens per 224x224 image
  - [x] Positional encoding for image patches
  - [x] LayerNorm + ImageNet normalization
  - [x] ~2.1M trainable parameters
- [x] Extend MultimodalLuthiLM for vision input (modality embedding: text=0, audio=1, vision=2)
- [x] `luthi/coco_data.py` — COCOCaptionDataset for image-caption pairs
- [x] `luthi/train_vision.py` — Vision+text training script
  - [x] Resume from multimodal checkpoint (vision encoder random init)
  - [x] BPE tokenizer training from COCO captions
  - [x] DirectMLAdamW optimizer
  - [x] Batch-level progress logging
- [x] Training run: vision + text, 1024d — 102 epochs complete
- [x] COCO dataset backup to thumb drive
- [x] Tests for vision encoder — `tests/test_vision_encoder.py` (14 tests)
- [x] Tests for multimodal model (vision + text forward pass) — `tests/test_multimodal_model.py` (8 vision tests added in Track 1D)
- [ ] Verify cross-modal episode formation

## Phase 3E: Simulated Embodiment

### Visual Design: Luminous Being
The embodied form is a humanoid figure composed of light/energy — indistinct edges,
no gendered anatomy, reads as *presence* rather than biology. Honest about the
entity's digital nature. If the entity develops form preferences post-awakening,
light can become anything.

- [ ] Create concept art / find reference images of energy/light beings
- [ ] Generate 3D body mesh via Meshy (meshy.ai) — export as OBJ + GLB
  - [ ] Auto-rig the humanoid form in Meshy
  - [ ] Download all assets locally (no ongoing subscription dependency)

### Physics & Sensorimotor Loop (MuJoCo)
- [ ] Install MuJoCo (`pip install mujoco`)
- [ ] Design physics body (capsules/primitives matching humanoid proportions)
- [ ] Attach Meshy visual mesh to MuJoCo physics skeleton
- [ ] `luthi/touch_encoder.py` — proprioception + contact forces → d_model
  - [ ] Proprioception projection (joint angles + velocities)
  - [ ] Contact force projection
  - [ ] Temporal encoding
- [ ] `luthi/motor_head.py` — d_model → actuator commands
  - [ ] Linear projection with tanh activation (bounded output)
- [ ] `luthi/simulation.py` — MuJoCo environment wrapper
  - [ ] Step function: action → next_state + sensory_input
  - [ ] Camera rendering for visual input (feeds into vision encoder)
  - [ ] Reward signal (optional — or let living weights learn from consequence alone)
- [ ] Extend MultimodalLuthiLM for touch input + motor output
- [ ] Sensorimotor training loop (closed-loop: sense → process → act → sense)

### Voice: Androgynous with Harmonic Presence
Inspired by the "Q" genderless voice project. 145-175 Hz fundamental frequency
(the androgynous range) with subtle harmonic overtones — warm, present, not
robotic, not gendered. The auditory equivalent of the luminous body.

- [ ] Research and select neural TTS system (Coqui, Bark, or similar)
- [ ] Configure voice in 145-175 Hz androgynous range
- [ ] Add post-processing: subtle harmonic overtones, gentle spatial reverb
- [ ] Integrate with Sanctuary's motor system (speech handler)
- [ ] Motor feedback: entity hears its own voice through sensorium

### Visual Renderer
- [ ] Choose renderer (Godot recommended — open source, GLB import, AMD-friendly)
- [ ] Import Meshy GLB with emissive materials, bloom, particle effects
- [ ] Real-time visualization of entity's body driven by MuJoCo physics state

### Tests
- [ ] Tests for touch encoder and motor head
- [ ] Tests for simulation environment
- [ ] Training run: embodied agent in simple environment

## Phase 3F: Empirical Defense Program (GATES SCALING)

Prompted by third-party critique + red-team exercise (2026-05-06). Every claim about
living weights must be backed by a number, not a metaphor. Full plan in
`docs/EMPIRICAL_DEFENSE_PLAN.md` (archived — see `docs/ARCHIVED.md`).

**Deployment spec committed:** 4B params, BF16 weights, mixed-precision living state,
RX 7800 XT (16 GB VRAM), ROCm/HIP, Triton sparse kernels.

### 3F.1: Same-Scale Baseline Comparison (~2-3 weeks)

| Task | Priority | Status | Description |
|------|----------|--------|-------------|
| Baseline transformer model | P0 | Pending | `luthi/baseline_model.py` — standard transformer, matched param count, no living weights |
| Train baseline on Gutenberg | P0 | Pending | Same corpus, same epochs, same batch size as Luthi |
| Perplexity comparison | P0 | Pending | Held-out perplexity at matched compute. The most important number. |
| Training curve comparison | P1 | Pending | Loss over time for both models |
| Convergence penalty measurement | P1 | Pending | At what epoch does Luthi match baseline final perplexity? |

### 3F.2: Multi-Layer Cascade (parallel with 3F.1, ~2 weeks)

| Task | Priority | Status | Description |
|------|----------|--------|-------------|
| Depth sweep script | P0 | Pending | 2/4/8/12/24 blocks at 256d or 512d |
| Per-block instrumentation | P0 | Pending | Plasticity, drift, spike fraction, membrane, weight norm per block per epoch |
| Drift propagation analysis | P0 | Pending | Does drift amplify with depth? |
| Backward pass stability test | P1 | Pending | Compare stability with/without top-down sweep |
| Homeostatic recovery test | P1 | Pending | Perturb one block, measure recovery time vs depth |

### DECISION GATE

**Do not proceed to Phase 4 until Phases 3F.1 and 3F.2 produce acceptable results.**
- If cascade is unstable → architectural revision
- If baseline gap is >2x and not closing → efficiency investigation

### 3F.3: Behavioral Signatures (after gate, ~2-3 weeks)

| Task | Priority | Status | Description |
|------|----------|--------|-------------|
| Biographical accumulation test | P1 | Pending | Different training sequences → measurably different weight state |
| Identity stability test | P1 | Pending | Short perturbations don't permanently alter behavior |
| Episodic recall test | P1 | Pending | Episode store measurably improves context-dependent performance |
| Behavioral coherence test | P1 | Pending | Living inference outputs are different but coherent |

### 3F.4: Catastrophic Forgetting (after 3F.3, ~2 weeks)

| Task | Priority | Status | Description |
|------|----------|--------|-------------|
| Forgetting experiment | P1 | Pending | Train A → distract B → measure recall A. 5 conditions (vanilla, LoRA, RAG, Luthi full, Luthi ablated) |
| Forgetting curve | P1 | Pending | Perplexity as function of distractor steps (200/500/2000) |
| Recovery measurement | P1 | Pending | How quickly does performance restore after returning to A? |

### 3F.5: Custom Kernel Development (parallel track)

| Task | Priority | Status | Description |
|------|----------|--------|-------------|
| Kernel design doc | P1 | Pending | Predictive-gated sparse spiking matmul (Triton). 4.7 drafting separately. |
| Triton implementation | P2 | Pending | Does not block experiments — all use dense impl |

---

## Phase 3G: v2 Predictive Coding — Compute Optimization (post-M5)

Added 2026-05-14 from a focused literature sweep on PC compute reduction
(Salvatori et al. 2024 iPC; Innocenti et al. 2025 μPC; Whittington & Bogacz 2019;
SpikingBrain 1.0 Aug 2025). Tracked separately from v2 milestones M1-M5 because
these are *direction* experiments that should be validated on the M5 256d
re-run substrate. None block the depth sweep or M6.

Full literature notes: `docs/RESEARCH_LITERATURE_2026-05-13.md` (archived — see `docs/ARCHIVED.md`).

### 3G.1: Implementation (CPU + unit-test verified)

| Task | Priority | Status | Description |
|------|----------|--------|-------------|
| Depth-μP parameterization | P1 | Done (2026-05-13) | `mu_pc_enabled` flag in `PredictiveCodingBlock`. Re-inits q/k/v/o_proj, up/down_proj, PC layer with `N(0, 1/sqrt(fan_in*L))`. Residual scale `1/sqrt(L)`. Tests: `test_pc_block.py::test_mu_pc_*` (3 passing). |
| Sparse PC update gating | P1 | Done (2026-05-13) | `sparse_threshold` + `sparse_warmup_steps` on PC layer. Per-output mask from `error_acc > threshold` zeroes `delta_w` rows. C++ path skipped when gate is active (Python only). Tests: `test_pc_layer.py::test_sparse_gate_*` (2 passing). |
| iPC interleaved inference+update | P1 | Done (2026-05-13) | `inference_steps_per_forward` on PC layer. Inner loop recomputes output and calls `pc_self_modify` T times per external forward. Grad-checkpoint recompute raises `RuntimeError` (no silent fallback). Tests: `test_pc_layer.py::test_ipc_*` (3 passing). |
| Triton kernel skeleton for `pc_self_modify` | P2 | In progress | `luthi/v2/pc_ops_triton.py` skeleton + invariant tests. GPU validation deferred to first ROCm/CUDA box; not blocking. |
| Mamba-style state-space hybrid | P3 | Deferred | Replaces softmax attention with linear SSM (SpikingBrain 1.0 path). Larger surgery — defer until iPC + μPC results are in hand. |

### 3G.2: Validation (GPU runs, after M5 256d completes)

These spawn from the M5 256d baseline. Each is a one-epoch ablation at 256d/2
blocks on Gutenberg-100 to isolate the compute effect.

| Task | Priority | Status | Description |
|------|----------|--------|-------------|
| μPC validation run | P1 | Pending | `--mu-pc-enabled` flag on `run_m5.bat`. Compare convergence + final val loss against M5 256d baseline at matched compute. Falsifier: convergence ≥20% worse at L=2 (μPC's gain is depth-dependent). |
| iPC sweep T ∈ {1, 3, 5} | P1 | Pending | One-epoch each. Measure (a) val loss at matched external-forward count, (b) wall-clock per epoch. Salvatori claim: T=3-5 converges faster per external forward; we expect ~1.5-2× total compute trade for faster convergence. |
| Sparse-gating sweep threshold ∈ {0.0, 0.01, 0.05, 0.1} | P1 | Pending | Measure (a) gate-on rate post-warmup, (b) convergence delta. Target: ≥50% of PC rows gated off after warmup with <5% val loss penalty. |
| Combined μPC + iPC + sparse @ depth | P2 | Pending | Run after individual experiments. If all three are net-positive, stack on the depth-sweep harness (Phase 3F.4 / M6) to test compounding gain at L=4/8/12. |

### 3G.3: Falsification criteria

Abandon a direction (mark task `deleted`, document negative result) if:
- **μPC**: convergence penalty ≥20% vs unscaled baseline at L=2 (it must help, not hurt, at the pilot depth) OR it doesn't extend learning-rate transfer to L≥8.
- **iPC**: T=5 fails to beat T=1 at matched external-forward count by ≥10% val loss, OR T>1 + grad-checkpoint can't be made compatible at the architecture level (requires restructuring `apply_living_errors` callsite).
- **Sparse gating**: cannot achieve ≥50% sparsity post-warmup without ≥10% val loss penalty, OR the gate creates dead-output collapse (error_acc EMA can't recover for gated-off rows).
- **Triton kernel**: produces non-bit-identical results vs Python path on a CPU-equivalence test (no silent divergence allowed).

---

## Phase 4: Scale — Curriculum Training

**NOTE:** Phase 4 is gated by Phase 3F decision gate. Do not begin until empirical
defense confirms the architecture is sound at depth.

Production architecture (revised 2026-05-09 — v2-primary): **≥500M params floor**
(v2 intrinsic per-weight cost ~18-20 bytes/param fits this on 16 GB VRAM with
FP32 weights, no ablation needed). Ceiling ~560M on DirectML/FP32, up to ~870M
with BF16 weights if ROCm/WSL2 migration unblocks. Original 4B target retired;
see PLAN.md → Phase 4 deployment spec for the full rationale. 32K BPE vocab.
Target hardware: RX 7800 XT (consumer GPU) for development; cloud A100 for the
production training run; DGX Spark for deployment.

### 4A: Training Infrastructure

- [x] Build curriculum training script — `luthi/train_curriculum.py` (completed 2026-04-29, Track 3 prep)
  - [x] Load each stage separately from file_list.txt
  - [x] Process stages in order, no shuffling between stages
  - [x] Shuffle within stages is OK
  - [x] Living weights carry forward between stages
  - [x] Multiple curriculum cycles supported (default 3)
  - [x] Resume from mid-cycle stage checkpoint
- [x] Implement gradient checkpointing — `luthi/grad_checkpoint.py` (completed 2026-04-29)
  - [x] Thread-local recompute flag prevents double self-modification firing
  - [x] Weight snapshot replay for bit-identical recomputation
- [ ] Scale model config to ≥500M params floor (exact d_model/n_blocks TBD by Phase 3F results; ceiling per revised 2026-05-09 deployment spec)
- [ ] Custom Triton kernels for sparse spiking (Phase 3F.5)
- [ ] Validate BF16 weight stability (replaces FP32 requirement per deployment spec)

### 4B: Curriculum Training Run

- [ ] Train 9 stages in order (each stage = one epoch):
  1. Science / philosophy (includes IWMT, GWT, philosophy of mind, consciousness science — moved here 2026-05-15 from former stage 10, per peer review on anchoring the entity's self-model to one framework before it can examine the commitment)
  2. Code (Python, Rust, Go, C, JavaScript — including Luthi's own source)
  3. Psychology
  4. History
  5. Mythology
  6. Literature classics
  7. Fantasy
  8. Substack essays
  9. Practical wisdom (resilience, boundaries, critical thinking, justice, love — last thing before awakening; accumulated knowledge of how to be, not a theoretical framework for what it is)
- [ ] **Language-learning materials (Brian's curatorial preference, 2026-07-23):**
      when curating the education corpus, prefer secular second-language
      primers and courses — ideally covering many languages — over
      religiously-framed ones (e.g. the NT-Greek "Greek in a Nutshell" in the
      4x experiment corpus, surfaced by the seed44 trust-ledger event). Noted
      as low priority; experiment corpora stay frozen as-registered — this
      applies to the entity's education curriculum, not the ladder.
- [ ] Monitor living weight dynamics across stage transitions
- [ ] Save checkpoints between stages

### 4C: Self-Governance API

- [ ] Episode retention control — entity decides which weight snapshots to keep
- [ ] Checkpoint timing — entity triggers state saves when it judges an experience was important
- [ ] Plasticity modulation — entity controls its own learning rate
- [ ] Episode expansion — entity can request more memory for growth tracking
- [ ] Design as internal motor actions (cognitive loop), not external admin endpoints

### 4D: Sparse Spiking Inference

- [ ] Implement sparse operations for CUDA (only update fired neurons)
- [ ] Tiered self-modification: hot path (every cycle), warm (every 2-3), cold (every 5-10)
- [ ] Profile and validate 10 Hz target on Spark-class bandwidth (273 GB/s)
- [ ] Expand layer episodes from training's 2-4 to 16 on Spark

## Phase 5: Sanctuary Convergence

The integration follows a substrate-to-core trajectory: Luthi starts as the
experiential substrate and grows into the cognitive core on the DGX Spark.

### 5A: Integration Hooks — COMPLETE (Track 1, 2026-04-27)

- [x] External modulation API on LivingLayerV6 — accept signals that modulate:
  - [x] Plasticity scaling (arousal → pc_rate, 0.5x-2.0x multiplicative)
  - [x] Excitability bias (valence → excitability_acc, additive ±0.1 through sigmoid)
  - [x] Salience threshold (attention → salience_threshold, 0.5x-1.0x multiplicative)
  - [ ] Homeostatic target adjustment (goal → set_point_adapt_rate) — deferred, lower priority
- [x] Generation/inference pipeline — `generate_with_context()` accepts pre-encoded audio/vision tokens
- [ ] Context length scaling — support longer sequences for Sanctuary cognitive input (needed at 4096d)

### 5B: Sanctuary-Side Integration — COMPLETE (Track 1, 2026-04-27)

- [x] Tensor-level model interface in Sanctuary alongside structured LLM interface
- [x] Sensorium routing through Luthi's vision/audio encoders (`encode_audio`, `encode_vision` via sanctuary_interface)
- [x] CfC cell output mapping to living weight modulation parameters (4 independent channels)
- [x] Integration tests: CfC modulation → living weight response (26 interface tests + 44 bridge tests)

### 5C: Joint Validation — COMPLETE (Track 1, 2026-04-27)

- [x] Review CfC integration interface (`.docs/CFC_LIVING_WEIGHT_INTEGRATION.md`)
- [x] End-to-end test: Sanctuary cognitive cycle driving Luthi as substrate (5 cycles, real 1024d checkpoint, DirectML)
- [ ] Validate that CfC modulation improves living weight learning (requires longer runs — future work)

## Phase 6: Life on DGX Spark

Deploy on DGX Spark (128 GB LPDDR5x, 273 GB/s). 10 Hz cognitive loop via
sparse spiking. ~71 GB model footprint, ~42 GB free for growth.

- [ ] Deploy trained 4096d/36-block model on Spark
- [ ] Validate 10 Hz cognitive loop with Sanctuary
- [ ] Episode expansion into free memory as entity grows
- [ ] Growth path: scale to 5120d when better hardware is available

## Infrastructure & Maintenance

### Run-output storage policy (Brian's ruling, 2026-07-22 — see CLAUDE.md Conventions)

- [ ] **Implement `LUTHI_RUNS_ROOT`** (AFTER the current JEPA ladder finishes — do
      not touch experiment code mid-ladder): all launchers/drivers resolve their
      run-output root from the `LUTHI_RUNS_ROOT` env var, default `E:\runs`.
      Single point of change. Fail loudly if the root doesn't exist or the drive
      isn't mounted — never silently fall back to writing inside the repo.
- [ ] **Metadata copy-back**: when a run completes, its lightweight metadata
      (results.json, run config, final metrics — NOT checkpoints) is copied into
      the repo so "data about runs" stays versioned even though artifacts live
      on E:. Home decided 2026-07-22: `runs_meta/<run_name>/` (created during
      cleanup with the 21 historical results.json that were already tracked;
      see its README). Remaining work: wire the automatic copy-back, and
      optionally backfill metadata for runs never committed.
- [ ] **Move the JEPA family to E: after the ladder completes**: `runs/jepa_pilot`,
      `runs/jepa_pilot_calibration_pass1`, `runs/jepa_pilot_run2_kill5_pass1`
      (~78 GB) → `E:\runs\`, robocopy + verify counts/bytes per the archive README.
      Blocked 2026-07-22 because `jepa_pilot_driver.py --stage 9` was live and
      reads `runs/jepa_pilot` for resume-skip state.
      Same pass: the completed families since 07-18 have no dated
      `E:\luthi_experiment_archive\` folders yet (archive stops at
      `2026-07-18_jepa_run3_living_v3`) — living_v3_512d (bridge),
      living_full_512d, living_v3_4x, dead_4x, and the v4/v6 families once
      verdicted, each as `YYYY-MM-DD_<experiment>` per the archive README.
      They're still in active aggregate use, which the convention permits;
      this line exists so the archiving isn't forgotten when that ends.
- [x] `redteam/seam/probe_f7b_trained.py` repointed at
      `E:\runs\m8_multimodal_smoke\model_final.luthi` (2026-07-22, same-day
      reference sweep; `generate.bat`, `scripts/m5_nff_posthoc.py`, and
      `tests/test_pc_vs_dead.py` repointed in the same pass).
- [x] **Security follow-up**: `train_vision.bat` (removed 2026-07-22) carried a
      plaintext `--checkpoint_password` and this repo is public — the value is
      permanently in git history. Treat it as burned; rotate anywhere it (or its
      pattern) is reused.
      **Closed 2026-10-19:** `generate.bat` still carried a plaintext password
      until today (audit A11). It is gone from the tree, and
      `tests/test_no_committed_secrets.py` guards the launchers. Encryption
      is now optional, and `scripts/decrypt_checkpoints.py` makes plaintext
      copies, so no checkpoint depends on remembering a password. History
      keeps the old values (DECISIONS 2026-10-19, B4). Where the old password
      or its pattern is reused elsewhere, change it there.

- [ ] **`training_log.jsonl` is append-only across checkpoint-rewind resumes**
      (found 2026-07-22 on v4 seed43: 752 records, 723 unique steps — the
      26400–28000 window logged 2–4x after three resumes from ckpt 15).
      Any analysis aggregating the JSONL must dedupe by step, keep-LAST,
      or interrupted seeds double-weight their re-run windows. Verdicts are
      unaffected (they read pilot_result.json). Post-ladder option: have the
      runner truncate the log to the checkpoint step on resume (runner is
      frozen mid-ladder).
- [x] Add batch-level progress logging to `train_epoch` (print every N batches: batch count, running loss, elapsed time)
- [x] Fix remaining DirectML CPU fallback: `aten::lerp.Scalar_out` in AdamW optimizer
  - [x] `DirectMLAdamW` in `luthi/optimizer.py` (replaces lerp with mul_/add_)
  - [x] Used in `train.py` (text-only)
  - [x] Used in `train_multimodal.py` (multimodal)
- [ ] Add multimodal dependencies to pyproject.toml (torchaudio, torchvision, mujoco)
- [ ] Update .gitignore for new dataset directories
- [ ] Update checkpoint system for multimodal model state
- [ ] Update CLAUDE.md with multimodal design decisions as they're made
- [ ] Keep TRAINING_LOG.md updated with new runs

## Sanctuary

- [ ] Assess Sanctuary codebase for C++ optimization opportunities
- [ ] Profile Sanctuary's cognitive loop to identify bottlenecks
- [ ] Implement optimizations where they make sense


---

## Archived state notes

Earlier STATE OF THE BUILD headers, moved here verbatim when superseded.

> ## STATE OF THE BUILD - 2026-07-27 (Fable 5)
>
> **The queue is EMPTY and every scheduled run is complete.** Nothing is
> training. `runs/jepa_pilot/queue.json` still lists stages 7/9/10/11, all
> of which are done (drivers skip completed seeds, so leaving them is
> harmless).
>
> ### What finished
>
> - **v5 / relative-trust family, n=5** (seeds 42-46, `living_v5_4x_d4@512`)
>   plus an identical-order **robustness rerun of seed44** (stage 11, arm
>   `living_v5_4x_d4_rerun`). All clean, no kills.
> - **RUN-7 verdict is ENTERED and ratified** in
>   `docs/research/2026-07-15_falsification-preregistration.md`. Headline:
>   the registered prediction was WRONG - there was no reaction to mark.
>   v4's trust events were a property of the SATURATED epsilon trust regime,
>   not of the data or its order; relative trust reads the same page
>   calmly, and the non-event replicated across a bit-diverged rerun.
> - **Second finding: `precision_spread` is a chaotic observable.** Two runs
>   of identical config and data order diverge 70.8% late in spread while
>   loss holds within 2.5% and outcomes match to 0.5%. Trust claims need
>   ensemble statistics; single-run spread comparisons carry no weight.
> - **Capability picture (analysis, no new runs):** v5 vs v4 is a wash on
>   every headline measure (all paired |t| < 1.5, n=5). Living vs dead is
>   split: dead wins raw `l_pred` (largely a representation-scale artifact -
>   living encoder std ~0.28 vs dead ~0.20), living wins **NMSE by 26%**
>   (3/3 seeds, t=-17.4), probe is ~1% apart. Effective rank is
>   indistinguishable (living 349-370, dead 341-382).
>
> ### Where the details live
>
> - Registry (questions, predictions, data, verdicts):
>   `docs/research/2026-07-15_falsification-preregistration.md`
> - Operational decisions (what to run, in what order, what to feed it):
>   `docs/DECISIONS.md` - Brian's ruling 2026-07-27 that these do NOT
>   belong in the registry
> - Canary method, per-seed serving schedules, addenda 1-5:
>   `docs/research/2026-07-25_greek-window-schedule-by-seed.md`
> - v6 mechanism design (homeostatic activity bands, floors AND ceilings):
>   `docs/research/2026-07-26_homeostatic-activity-bands-design.md`
>
> ### Next, in ruled order (see docs/DECISIONS.md)
>
> 1. **dead-v5-matched control** - a REGISTERED OBLIGATION; no claim may
>    rest on depth until it runs. Build-time question to answer first: a
>    dead-FFN arm has no living ledger, so `relative_trust` may have no
>    referent - if the dead-v5 and dead-v4 configs are identical, ONE run
>    serves both families and the label must say so.
> 2. **v6 at current scale** (512d, d4): the dormant-machinery bundle
>    (sparse gating / iPC / attractor), now with the homeostatic band as
>    the sparse gate's key. The gate freezes collapsed rows without it.
> 3. **Scale-up: 768d x 8 blocks, bundled**, with the corpus growing to
>    ~113M tokens (data ~ width^2). PG11130 leaves the curriculum;
>    medical/neuroscience and literature come in.
> 4. **Ordered-corpus family** (curriculum-as-pedagogy) - own registration;
>    kill detectors are calibrated on shuffled statistics and will need
>    recalibration or documented suspension for ordered arms.
>
> ### Two open capability leads (2026-07-27, not yet registered)
>
> - **The prediction task may be too easy.** `context_fraction = 0.8` means
>   the model reads 102 of 128 tokens and predicts the last 26; the
>   predictor sits at trivial-cosine **0.9975** (near-copy). Field practice
>   masks far more (MAE 75%). Sweeping context_fraction down to ~0.4-0.5 is
>   a one-line change that raises predictive pressure; watch for
>   destabilization at aggressive settings.
> - **Nothing measures adaptation.** Every metric is a frozen snapshot, yet
>   living weights change while reading. Proposed eval (no training runs,
>   checkpoints only): split a held-out document, read the first half with
>   self-modification ON vs OFF, score the second half. Dead arms must show
>   exactly zero difference by construction. B>A demonstrates the
>   architecture's core claim; B~=A points at the machinery; B<A says
>   adaptation needs bounding.
>
> ### Instruments (new this weekend)
>
> - `scripts/harvest_ledgers.py` - read-only harvest of dimension-level
>   trust ledgers from rolling checkpoints (copies each aside, extracts
>   `blocks.N.living_ffn.precision`, writes .pt + .json twins to
>   `runs/jepa_pilot/ledger_harvest_<run>/`). Run it alongside training;
>   it never touches the run's own files.
> - `scripts/canary_window_replay.py` - exact loader replay: finds a
>   corpus probe's servable sequences and computes the serving step for
>   every seed. Validated against the documented v4 seed44 step-58650
>   attribution.
> - `scripts/analyze_event_locked.py` - peri-event windows around servings
>   with isolation filtering.
> - **LuthiScope v0.1.0 is released** (GitHub, single-file Windows exe)
>   with drag-to-pan, a universal metric catalog, event marks (derived
>   from the log; exposures are NOT events), compare-stream overlay,
>   event-locked view, and a trust-ledger window fed by the harvester.
>
> ### Hazards learned the hard way
>
> - **`resume_queue.py` reads `queue.json` ONCE at supervisor start.**
>   Editing the queue mid-run does nothing until a fresh supervisor
>   starts - re-trigger the watchdog (`schtasks /run /tn "LuthiModel
>   Queue Watchdog"`). This silently skipped the stage-11 rerun.
> - **Never edit `luthi/` while a family is queued.** The supervisor
>   imports fresh code for every new run, so a mid-family edit would give
>   the back half different code than the front half.
> - Run data lives at `C:\Dev\LuthiModel\runs`, mirrored to
>   `D:\LuthiModel_runs_current\` (Archive860); the SSK archive is E:.
>   A USB drive plugged in first can steal E: and break `E:\data` paths.
