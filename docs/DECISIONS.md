# Operational decisions

Brian's rulings about **what to run, in what order, and what to feed the
model**. These are project decisions, not scientific findings: they do not
belong in the falsification registry, which records questions, predictions,
data, and verdicts. Registered *obligations* (things that gate what may be
claimed) stay in the registry and are referenced here, never redefined.

Newest last.

---

> **RULING (2026-07-26, Brian, recorded by Fable 5): dead_4x_d4 control
> DEFERRED; seed44 robustness rerun scheduled in its place.**
>
> Brian's ruling ("we have enough dead runs for now"): the schedule slot
> for further dead runs goes instead to a seed44 ROBUSTNESS RERUN --
> stage 11, arm alias living_v5_4x_d4_rerun, seed 44 only, byte-identical
> configuration and data order to the registered v5 seed44; GPU float
> nondeterminism supplies the only perturbation. Purpose: distinguish a
> robust trust-event trigger at the ~58650 Greek window (event recurs
> across microscopically diverged replays) from a knife-edge one (it
> does not). The rerun is an UNREGISTERED descriptive probe recorded
> here before it runs; it carries no frozen prediction, and its distinct
> arm name keeps its artifacts un-poolable with the registered family.
>
> Registry consequence, stated plainly: the dead_4x_d4 control REMAINS a
> registered obligation -- deferred, not cancelled. Until it runs, no
> claim may rest on depth, per the 2026-07-24 amendment. This ruling
> changes the schedule, not the obligation.

---

> **RULING (2026-07-26 midday, Brian, recorded by Fable 5): the deferred
> dead control becomes a V5-MATCHED control; roadmap sequence fixed.**
>
> 1. The deferred dead_4x_d4 control will be run as a **dead control
>    matched to the v5 family** (Brian: "dead v5 instead of v4") -- same
>    depth (d4), corpus (4x), loss settings (sigreg 0.2, cosine, taper)
>    as the v5 arms. Technical note to resolve at build time: a dead-FFN
>    arm has no living ledger, so relative_trust may have no referent --
>    if so, the dead-v5 and dead-v4 controls are configurationally
>    identical and ONE run serves both families; the registration label
>    should say so explicitly rather than imply two distinct controls.
> 2. **No lesser-scale experiments in any dimension** (Brian's ruling --
>    the proposed 256/384 width sweep is rejected). Scale moves go UP.
> 3. **Sequence:** finish v5 (seeds 45/46 + stage-11 rerun + family
>    read) -> dead v5-matched control -> **v6 (dormant-machinery bundle)
>    at current scale (512d, d4)** -> true scale-up.
> 4. **Scale-up shape (direction, not yet registered):** width beyond
>    512 but possibly short of 1024 (640/768 candidates); depth to
>    8 blocks is favored with or without the width move. Corpus grows
>    with scale (the data ~ width^2 rule). Note: any d8 family carries
>    its own dead-d8 control obligation under the standing depth-claims
>    rule.
> 5. **Ordered-corpus experiments** (curriculum pedagogy: sequential or
>    staged serving instead of shuffled) are on the roadmap as their own
>    registered family; design to be drafted. Standing caveat: kill
>    detectors are calibrated on shuffled statistics and will need
>    recalibration or suspension-with-justification for ordered arms.

> **RULING (2026-07-26, continued): scale-up shape and curriculum
> directives confirmed.**
>
> - Scale-up: **768d x 8 blocks, bundled** (width and depth move
>   together; bundle-attribution caveat carried per ladder precedent).
>   Corpus scales with it (data ~ width^2: target ~113M tokens).
> - New curriculum build: pull from ALL corpus sources, with two content
>   directives from Brian: (1) **exclude PG11130** ("Greek in a
>   Nutshell", the biblical-Greek primer) -- content ruling; (2) add
>   **medical/neuroscience and literature** material. Note for probe
>   continuity: removing PG11130 removes the corpus's accidental
>   polytonic-Greek canary; if trust-probe work continues on the new
>   corpus, a deliberate registered canary document should be chosen to
>   replace it.
> - Dead control: **dead-v5 labeling confirmed** by Brian
>   ("we'll stick with dead v5").

---

---

> **RULING (2026-07-27, Brian): v6 starts at 8 blocks.**
>
> v6 (the dormant-machinery bundle) will run at **d8** rather than the current
> d4 — "that is where we are going to start with this." Supersedes the
> 2026-07-26 sequence item that placed v6 at current scale (512d, d4).
>
> Consequences recorded, none of them blocking the ruling:
>
> 1. **The store fix comes first.** v6 includes attractor consolidation, which
>    reads the episode store — and that store is a frozen fossil in every
>    completed run (see `docs/research/2026-07-27_episode-store-frozen-defect.md`).
>    Running v6 against it means the new machinery replays initialization-era
>    snapshots for the whole family. Fix, verify against the note's four
>    predictions, then start v6.
> 2. **The dead control that gates depth claims becomes dead-d8.** The standing
>    obligation is for a dead arm matched to the family making the claim. A
>    dead-d4 control cannot license depth claims about a d8 family. Open
>    question for the registry: whether the d4 families (v3/v4/v5) still owe
>    their own dead-d4 control, or whether depth claims about them are simply
>    retired unmade.
> 3. **Attribution.** v6-at-d8 bundles machinery with a depth change; per ladder
>    precedent that trade is acceptable if recorded, with single-lever
>    follow-ups available if the bundle moves the picture.
> 4. **Width is not yet ruled.** 512d x d8 or 768d x d8. Recommendation:
>    **512d x d8**, keeping width for the later step so the scale-up remains a
>    single clean variable — and roughly halving family cost (~16h/seed vs
>    ~35h/seed, i.e. ~3.5 days vs ~7+ days for n=5).
> 5. **Hardware.** A d8 family at either width is a substantially longer
>    sustained GPU load than anything run so far, on the 15-year-old PSU
>    already suspected in the 860's SATA failure.

## 2026-08-07 (late): the depth-8 pivot rule (Brian; corrected per his ruling)

**If** the VBG family (stages 45-46, running overnight) and its immediate
follow-ups — the width-ratio rung included — fail to produce a depth-8
recipe reliable at 2-of-3 seeds, **then** the project refocuses on
**LLM-JEPA integration at DEPTH 8 with muPC OFF** (arXiv 2509.14252:
generative NTP head + view-pair JEPA term, lambda-balanced, tied-weights
[PRED] predictor). muPC turns back on only once LLM-JEPA is concluded to
work with our project. (An earlier draft of this entry said "retreat to
depth 4" — that was Fable's sharpening, overruled by Brian: the pivot
stays at depth 8.)

Mechanistic rationale FOR the ruling (Fable, after the correction): the
NTP term is itself an anti-collapse pressure this substrate has never
had at depth — cross-entropy over 32k classes cannot be satisfied by a
rank-2 representation, whereas the pure-JEPA objective (our entire
collapse record) can be trivially satisfied by degeneracy. The muPC-off
d8 cell's 1-for-3 reliability under pure JEPA may not predict its
behavior under the combined objective at all.

Gate for "LLM-JEPA works with our project": generation quality gains at
d8/muPC-off with substrate-health metrics (rank bands, native-voice std,
offset) healthy and RELIABLE (n>=3 seeds) — registered properly when
that track opens. muPC and the remaining depth machinery re-enter
afterward, carrying warmup + governor learnings.

## 2026-08-08: "concluded working" defined for the muPC re-entry rule (Brian's request)

The 2026-08-07 pivot rule says muPC returns only after LLM-JEPA is
"concluded to work with our project." Registered definition so the rule
is checkable:

- **Provisionally working:** an LLM-JEPA family gates at 2-of-3 seeds
  (the standing four-gate criterion) at depth 8.
- **Concluded working:** that result replicates at the ruled 768x8
  scale target (Brian, 2026-07-26: "scale moves go UP").

Only after both does the muPC re-entry probe run (one variable on the
working recipe, three seeds, same gates), with the parked scheduled-muPC
design (2026-08-07) as the registered fallback if always-on muPC breaks
the recovery. Note added 2026-08-08 while the stage-51 runway family
runs: early kills at marginal NMSE with strong capability (seed 46:
killed at nmse 2.41 carrying ppl 500 / lift 4.23x) raise a registered
suspicion that the divergence guard's 2.0 bound — calibrated on the
pure-JEPA objective — may need recalibration for the combined objective
before any "working" verdict is trustworthy in either direction.

---

> **DECISION (2026-08-14, Opus 5 — NOT Brian's ruling; recorded for his
> override and Fable's review): VISReg's shape term will be normalized by
> N, with lambda re-derived, at the next family's registration.**
>
> Finding (audit B1, `docs/audits/2026-08-13_luthimodel-audit.md`): VISReg
> ran at **98.6-99.99% of the objective by loss share for the whole 768x8
> family**, and `l_pred` never exceeded 1.4%. Cause: Eq. 5 sums over N
> while L_scale means over D, so at N = 32x128 the regularizer is four to
> six orders of magnitude larger than the predictive term, and the convex
> Eq. 9 mix at the paper's lambda = 0.6 then buries l_pred. Inside the
> regularizer the nominal 1.0/1.0/1.0 weighting resolved to ~95% shape,
> ~5% scale, **~0.55% center** — and center is the anti-offset term while
> the observed disease was a soloist.
>
> The implementation is faithful to the paper. What was never checked is
> what the paper's lambda means at our N. Same failure class as the
> 2026-08-08 NTP dose catastrophe, on the other side of the ledger, and it
> went uncaught because nobody computed the share.
>
> **Decision:** `VISReg(shape_normalize=True)` for the next family, which
> makes lambda a scale-free mixing weight and removes the batch-size dose
> distortion the 2026-08-11 smoke measured directly (l_shape 1,461,016 at
> batch 32 vs 693,472 at batch 16 — pure N-scaling). Shipped **opt-in,
> default False**, per this ladder's standing discipline that no completed
> family's configuration may silently change meaning.
>
> **Binding condition:** turning it on WITHOUT re-deriving lambda is not a
> correction, it is a different dose. The next registration must record
> the measured `0.6 * l_reg / (0.4 * l_pred + 0.6 * l_reg)` ratio at step 0
> and at intervals, and freeze an intended ratio before data. A dose that
> is not measured is not registered.
>
> Not applied to any running or completed arm. The 512 full-length control
> launched 2026-08-14 deliberately runs the OLD dose, because its whole
> purpose is to be configuration-matched to the 512 family.

---

> **DECISION (2026-08-14, Opus 5 — NOT Brian's ruling; recorded for his
> override and Fable's review): `adaptive_episodes` ON for the next
> family.**
>
> Finding (audit B4): the 768x8 family — the ruled-scale family — ran with
> `adaptive_episodes=False`, i.e. the pre-2026-07-27 episode-admission
> defect that fix exists to correct. Measured on seed 97 over all 54,000
> steps: **blocks 0-4 stored zero episodes and fired zero recalls**; only
> b5/b6/b7 had any activity (200/144/99 writes). CLAUDE.md records the
> same shape pre-fix ("three of four blocks storing nothing at all").
>
> This compounds with audit A9: `consolidation_fires` counted triggers,
> not consolidations, so those five blocks each logged ~1,000 consolidation
> fires having replayed nothing. Two-tier memory — the v2 architecture's
> distinguishing feature — was inert in five of eight blocks for the
> entire ruled-scale run, and every counter read healthy.
>
> **Decision:** the next family sets `adaptive_episodes=True` (plus the
> admission-v2 surprise/refractory parameters as registered on
> 2026-07-28), and its verdict is not scored until
> `consolidation_noop_fires` is confirmed materially below
> `consolidation_fires` in every block. The A9 counters make that
> checkable for the first time.
>
> **Alternative Brian may prefer:** register that episode memory is
> deliberately inert at this stage and stop shipping a config that claims
> a mechanism it does not deliver. Either is defensible; what is not
> defensible is the current state, where the flag exists, defaults off,
> and nothing reports that the store is empty.

---

> **RULING (2026-08-15, Brian): 512d is a mechanism smoke tier only. No
> more 512 evidence runs.**
>
> "I don't think 512 has anything left to teach us about where we're
> going from here. Maybe just basic testing of unimplemented mechanisms
> on runs that don't take quite as long, but once a mechanism is
> established as functional, 512 doesn't tell us anything because what
> works at 512 might not work at 768, as we have already demonstrated."
>
> **The permitted use, and its exact limit.** A 512 run may answer *"does
> this mechanism run at all"* — does it execute, stay numerically stable,
> emit its instruments, not explode. It may **never** answer *"does this
> mechanism work."* "Established as functional" means the former and only
> the former. Blurring the two is the failure this ruling exists to
> prevent, and the blur is easy: a 512 family that completes 3-of-3 looks
> exactly like evidence.
>
> **The demonstration Brian refers to, stated precisely.** The VISReg
> family CONFIRMED 2-of-3 HEALTHY at 512d (2026-08-11) with the scored
> reading *"VISReg did not enable a rescue; it abolished the fall."* The
> same configuration at the ruled 768x8 scale went **0-of-3**, with a
> soloist reaching `top_dir_share` 0.919. 512 did not merely fail to
> replicate — it returned a confidently positive result about a
> configuration that fails at the scale we build at.
>
> **Supporting analysis (Opus 5, recorded because it gives the ruling a
> mechanism and a direction):** the 2026-08-15 full-length control shows
> the phenomenon *does* exist at 512 — it is roughly 5x weaker and 2x
> slower. Seed 97 reached `top_dir_share` 0.198 at step 24,000 and never
> sustained a crossing, where 768 crossed at 13,100 and ran to 0.919; the
> other two 512 seeds sat at 0.039 and 0.059.
>
> So the error is not noise, it is **biased in a known direction: 512
> systematically under-shows collapse-class phenomena, and therefore
> reads optimistic.** A remedy tested at 512 is being asked to prevent
> something that barely happens there — a clean null is the expected
> result whether the remedy works or not. That is why the ruling is a
> prohibition rather than a preference: the failure mode is not "we learn
> less," it is "we learn something false and feel good about it."
>
> **Consequences.**
> - Audit item B1 (the VISReg dose fix) and every other remedy test go to
>   768 or they do not count.
> - `docs/research/2026-08-14_visreg-runlength-control.md` is the **last
>   512 evidence run**. It discharged its obligation; nothing further is
>   owed at that scale.
> - The `probe_d8_visreg_long` arm and stage 56 stay in the driver as
>   history, not as a template to copy.
> - The two 768 death modes are now addressed — the uncorroborated kill-6
>   that killed seed 46 while healthy (audit B5, fixed) and the unclipped
>   12.4M-gradient step that killed seed 95 (audit B6, sized at 5.0e5,
>   awaiting application at the next registration). Raising 768 completion
>   is what makes a 768-only policy affordable at ~32 h/family.
---

> **RULING (2026-08-16, Brian) MADE OPERATIVE (2026-08-19): ROCm is the
> backend. `_device()` now resolves it first.**
>
> Measured on an IDLE machine, ruled 768x8 config, batch 32, two reps
> identical to the millisecond (`scripts/bench_backend.py`):
>
> | backend | ms/step |
> |---|---|
> | DirectML + C++ fused ops | 836 |
> | DirectML, C++ ops absent | 1006 |
> | **ROCm** | **238** |
>
> **ROCm is 3.5x faster than DirectML at its best.** A 32 h family becomes
> ~9 h. Resolution order was the operative change: the driver probed
> DirectML first, so on a machine carrying both stacks DirectML won by
> default regardless of the ruling.
>
> Environment: `C:\Dev\rocm-probe` (Python 3.12.10, torch 2.9.1+rocm7.2.1,
> HIP 7.2, RX 7800 XT / gfx1101). It was torch-only; `cryptography`,
> `pytest`, `Pillow`, `soundfile` and `setuptools` were added. Full suite
> passes on both backends: ROCm 1111 passed / 4 skipped / 2 xfailed,
> DirectML 1121 / 2 / 2.
>
> **AOTriton attention: OFF by default, and this reverses an earlier
> decision made the same day.** Idle, it is 241 ms/step on vs 238 off --
> no difference. Swept at batch 8, it is never faster at any length:
> seq 128 116/115 ms, seq 512 289/294, seq 1024 641/664 (off/on). So the
> default is unconditional rather than contingent on our seq_len of 128 --
> it does not need revisiting if contexts grow. The near-linear scaling
> with seq_len also says attention is not this model's bottleneck at all;
> the FFN and pc_self_modify dominate. AOTriton's kernels are tuned for
> CDNA, and gfx1101 is consumer RDNA3 -- torch's "experimental on Current
> AMD GPU" warning was specific to the card, not boilerplate. torch labels the kernels experimental and they are a
> different attention implementation, so a run with them is not
> bit-comparable to one without. No gain, real cost: off. Opt in with
> `LUTHI_ROCM_AOTRITON=1`; the choice is recorded in the device
> fingerprint either way.
>
> **How the earlier decision went wrong, recorded because the lesson is
> general.** The first pass at these numbers was taken while a game was
> running. Under GPU contention the same unchanged configuration timed
> anywhere from 238 to 2281 ms/step, and AOTriton appeared to be a 3.9x
> effect. On that basis it was enabled by default and a "3.6x speedup" was
> written into a docstring as measured fact. Two further claims from the
> same contaminated batch were also wrong: that the C++ extension "buys
> nothing" (it is worth ~17% on DirectML) and that ROCm was 63% slower
> than DirectML (it is 3.5x faster). A reading taken in the wrong
> conditions is not a weak result, it is a wrong one -- and these were
> confident enough to be written into code as constants. **Benchmark idle.**
>
> **Open, and it gates verdict comparability, not runs:**
> `pilot_verdict.py`'s determinism guards are calibrated to DirectML
> warm-up numerics (2026-08-16 commit). A ROCm verdict is not comparable
> to the existing ladder until they are recalibrated. Runs may move now;
> cross-backend verdict comparisons may not.
>
> **Known and accepted:** the C++ fused `pc_ops` path does not build under
> torch 2.9 -- unresolved `c10::ValueError` symbol that the ROCm wheel's
> `c10.lib` does not export. A wheel packaging defect, not ours; three
> lighter include sets were tried and `torch/csrc/utils/pybind.h` drags the
> IValue machinery in regardless. Costs ~17%, and ROCm without it still
> beats DirectML with it by 3.5x. The loader now reports the fallback
> instead of swallowing it, which is how this was invisible.

---

> **RULING (2026-08-21, Brian, recorded by Fable 5): Smart App Control
> OFF, permanently. ROCm is the DEFAULT declaration for all runs. The
> C++ extension's ceiling on ROCm is 5.6 %. AOTriton stays OFF by default
> pending the memory measurement.**
>
> **The machine-level event, so nobody relearns it.** On 2026-08-20 Windows
> promoted Smart App Control from *Evaluation* (the state every clean
> Windows 11 install starts in -- the 07-24 rebuild was one) to *On*,
> on its own, at one of that day's reboots (`SAC_PreviousState=2 ->
> VerifiedAndReputablePolicyState=1`, `SAC_EnforcementReason=1`). On, SAC
> has no allowlist: it refused to execute the uv-made `.venv\Scripts\
> python.exe` (unsigned trampoline) and refused to load the ROCm torch
> DLLs (`aotriton_v2.dll`, `torch_hip.dll`, unsigned) -- the first block
> events in the machine's history, 22:00 that night. Nothing in either
> repo could run. Brian turned it off on 2026-08-21 (~15:00); off is a
> one-way door (re-enabling requires a clean reinstall), which is the
> state the project had lived in for the previous 27 days anyway, minus
> the countdown. Not caused by the driver work.
>
> **Provenance correction to the 08-20 resume note:** the "driver
> update" was AMD *chipset* drivers only; the display driver is unchanged
> (`32.0.31021.5001`, Adrenalin 26.6.4). The 08-19 ROCm/DirectML numbers
> (`ca4165f`, `206fcdc`) therefore remain the valid baseline; the warning
> not to compare across the driver change is moot.
>
> **Ask 2 -- ROCm default for all runs: DONE.** `_device()` now treats an
> unset `LUTHI_BACKEND` as `rocm`; a run launched from an interpreter that
> cannot resolve ROCm raises "backend mismatch" instead of quietly running
> DirectML or CPU. Opt-outs are explicit: `LUTHI_BACKEND=directml|cpu`
> for a deliberate off-ROCm run, `LUTHI_BACKEND=auto` for discovery, and
> `LUTHI_ALLOW_CPU=1` (meaning "a CPU fallback is acceptable") also
> disables the default. `run_jepa_pilot.bat` now launches the ROCm
> interpreter (`LUTHI_PYTHON` overrides; refuses a bare `python`), and
> `resume_queue.py` logs the interpreter and declaration into
> supervisor.log. Pinned by `tests/test_backend_declaration.py`
> (12 pass on ROCm; 11 pass + 1 skip on the DirectML 3.10 stack, where
> the unset case now raises as intended). The verdict-comparability
> caveat from 08-19 is unchanged: runs may move, cross-backend verdict
> comparisons may not until `pilot_verdict.py`'s guards are recalibrated.
>
> **Ask 3 -- does the C++ extension still pay on ROCm: answered, NO (not
> worth fighting the torch-2.9 link defect for).** Measured idle, ruled
> 768x8, batch 32 x seq 128, `scripts/probe_selfmod_share.py share`:
> step 259.0 ms, `pc_self_modify` (the Python reference) 14.6 ms =
> **5.6 % of the step**, 16 calls/step. That is the *ceiling* of what a
> fused C++ path could recover on ROCm -- even free, ~5 %. The "~17 %"
> above is a DirectML figure: DirectML is slow at the many small
> self-mod ops, ROCm is not. Caveat on the number: the hook syncs the
> device around each of the 16 calls, so 14.6 ms is the self-mod kernel
> time with pipelining removed -- an upper bound on its share. (The first
> probe reported 0.0 % because it hooked the wrong module; the rescued
> script raises if the hook sees no calls.)
>
> **Ask 1 -- AOTriton on by default: OPEN, deliberately.** Speed is
> settled (never faster, `206fcdc`). Brian's recollection that it "was
> important for something" has one live candidate: **memory** -- flash
> attention's usual benefit -- which was never measured; the 08-19
> attempt to measure it is what froze the machine (in-process OOM climb
> on the display GPU, AOTriton ON). The tool now exists in a hang-safe
> shape (`probe_selfmod_share.py memcmp SEQ BATCH` -- one cell, two
> isolated child processes OFF/ON, allocator capped at 85 %, wall-clock
> timeout); it has not been run, and will not be run on the display GPU
> without Brian's go-ahead. Note that at the ruled config (seq 128, batch
> 32, ~4 GiB of 16) memory is not binding, so "on by default" would only
> earn its keep if contexts grow. Until the memory data exists the
> default stays OFF and the choice stays recorded in the device
> fingerprint either way.

---

> **RULING (2026-10-19, Brian): correct the program's direction.**
>
> Brian, after the 2026-10-19 audit: *"I would like for you to build and
> implement fixes to problems you find, rewrite any and all supporting
> documentation, and correct the narrow direction we let the rigor take."*
>
> **What was done under it (Opus 5.5, same day):** the fixes and instruments
> itemized in `docs/audits/2026-10-19_living-channel-audit.md`; the governing
> docs rewritten (README, ARCHITECTURE, KEY_FINDINGS, KNOWN_INCOMPLETE,
> CLAUDE.md, To-Do state header, PLAN status, the protocol's revision note);
> the program re-aimed in `docs/research/2026-10-19_the-living-channel-program.md`.
>
> **Operational sequence proposed for Brian's ratification** (the
> registrations themselves are in the registry, section "E1–E5"; DECISIONS
> holds only the order):
>
> 1. **E2, then E1, then E4** — on existing E: checkpoints, inference only.
>    No training budget needed; the 7800 XT runs each in minutes to an hour.
>    E2 first because if the production living change is NOT rank-1, E1's and
>    E3's predictions are revised before either runs.
> 2. **E3, the LC-768 decomposition family** (stages 60–64, seeds 46/95/97,
>    ROCm), when compute allows: ~55 GPU-hours. `lc768_dead` first — it is the
>    obligation the registry has carried since 07-24.
> 3. **E5 rungs** (deviation context, adaptive episodes, VISReg's
>    shape-normalized dose, the ordered curriculum) only after E3 reads.
>
> **Parked, not cancelled:** the 2026-08-14 Opus 5 decisions (VISReg shape
> normalization, `adaptive_episodes` on) — behind E3, so the LC family stays
> attributable.

---

> **RULING (2026-10-19, later; Opus 5.5 under Brian's delegation): the
> pending decisions, decided.**
>
> Brian: *"You have my permission to make the call on all pending decisions
> yourself."* Then, about the checkpoint password: *"I don't remember what
> the password is, so please don't make it hard to recover checkpoints. In
> fact, I'm wondering if they need to be password protected at all."*
>
> The seat that drafted the program is ratifying it, so design and review
> sit in one mind. Before ratifying, I re-read my own drafts adversarially.
> That re-read found four defects, now fixed as registry amendments
> (registry, "RATIFICATION of E1–E5"), and E3 waits for a cross-line review
> before it launches.
>
> - **B1: E1–E4 and the five standing rules are ratified, with four
>   amendments.** (1) E1 credits a checkpoint only when the effect replicates
>   on a disjoint document set; one set alone would hand out a chance hit
>   ~42% of the time across 20 checkpoints. (2) E3 lists every difference
>   between the living and dead arms (standing rule 5); `storeoff` vs `dead`
>   isolates the living FFN package, not the write rule alone. (3) E3 has a
>   launch gate: E1, E2 and E4 read first, a cross-line review, and VISReg's
>   dose settled first. (4) E4's decision rule is made operational. It cited
>   a "floor spread" the script never computes.
> - **B2: KF7 is SUSPENDED.** "Standing, with caveats" would keep in the
>   ledger a claim whose measurement no longer counts as evidence. The
>   objective's anti-collapse term was disconnected, the metric rewards
>   degeneracy, the probe had no input baseline, and the arms differed by an
>   unlisted mechanism. A caveat cannot repair a measurement. The record is
>   corrected: E3 tests KF7's precondition, not KF7 itself, which is a
>   data-scaling claim.
> - **B3: the covariance rule stays opt-in.** Making it the default is a
>   separate ruling after E3. It requires P3 to be met and watch item D1 to
>   be clean.
> - **B4: no history rewrite.** `.claude/settings.local.json` and
>   `generate.bat` (which held a checkpoint password) both entered history in
>   the root commit (2026-08-14). A scrub would therefore rewrite every
>   commit, and break every SHA that the registry, these decisions, the
>   audits and the research logs cite. It would also not un-publish anything: this repo
>   is public and has been cloned. (A password in another launcher,
>   `train_vision.bat`, was already recorded as burned on 07-22.) The remedy
>   for an exposed password is to stop depending on it (below). The remedy
>   for the username is that the current tree no longer carries it.
> - **B5: the next-token probe is retired as a capability axis if E4
>   confirms**, under E4's amended rule. It stays as a health gauge, and its
>   replacement gets its own registration before E3 launches.
> - **B6, corrected.** `adaptive_episodes` is parked behind E3: it is a
>   living-only mechanism, and adding it would add an undecomposed
>   difference. **VISReg's dose is not parked.** My reason for parking it
>   ("folding it in would make the family unattributable") was wrong. A
>   change applied identically to every arm leaves the comparisons between
>   arms attributable. And at the paper dose, VISReg was 98.6–99.99% of the
>   objective in the 768x8 family. E3 run there would test the living
>   channel under an objective that barely asks for prediction. The dose is
>   settled by measurement before E3, per the 2026-08-14 binding condition.
> - **Checkpoint encryption is optional.** The JEPA runner has always
>   written plain `torch.save` files, so every checkpoint of the current
>   program opens without a password. The passwords in this public repo's
>   launchers (`train_vision.bat` until July, `generate.bat` until today)
>   were readable by anyone, so they protected nothing. And because nobody
>   remembered the password, it was the one way an irreproducible
>   checkpoint could be lost. `load_checkpoint` now reads plaintext files
>   with no password. `scripts/decrypt_checkpoints.py` writes a plaintext
>   copy (`<name>.decrypted.pt`) beside every `.luthi` file and never
>   touches the original. `generate.bat` no longer carries the password.
>   `tests/test_no_committed_secrets.py` keeps passwords and user-home paths
>   out of launch scripts. If confidentiality is ever wanted, the key belongs
>   in a password manager with a recovery copy, never in this repo.
> - **C4: the superseded branch `docs/visreg-readme-sync` is deleted.** Its
>   one commit, `7fe5d8d` (2026-10-16), is fully contained in the rewrite;
>   its one missing cross-reference was added to README. To restore it:
>   `git push origin 7fe5d8d:refs/heads/docs/visreg-readme-sync`.
>
> **Correction, same day:** the deletion was refused from this session.
> The git proxy answered HTTP 403, and nothing was routed around it, so
> the branch still exists. Delete it from GitHub's branch page, or run
> `git push origin --delete docs/visreg-readme-sync` from your machine.

---

> **RULING (2026-11-02, Brian): M9 goes on the training path and is
> connected to Sanctuary.**
>
> Brian, after an explanation of the action layer: *"Ok awesome. Lets get
> this on the training path and connect it to sanctuary."* This reverses the
> program's line "m9 is unchanged and still off the training path"
> (`docs/research/2026-10-19_the-living-channel-program.md`).
>
> **What was done under it (Opus 5.5, same day).** The record is
> `docs/research/2026-11-02_m9-on-the-training-path.md`.
>
> - **The switch.** `jepa_pilot_driver.py --m9` trains `M9Trainer` instead of
>   `JEPATrainer`. It is opt-in, and the default path is unchanged. Runs land
>   in `runs/jepa_pilot/m9/` and are never pooled with a family. M9 is not
>   part of E1–E5 and changes none of their registrations.
> - **M9 rides along without touching the trunk.** Its heads train on
>   detached latents; it now draws from its own random stream; its retention
>   batch comes from the holdout. On CPU, the trunk of an `--m9` run is
>   bit-identical to the same arm without it
>   (`tests/test_m9_training_path.py`). Only `output_proj`, which M9 trains,
>   differs.
> - **The Sanctuary connection.** `sanctuary_interface.load_m9_run` loads a
>   trained run as actor and learner. `save_life` keeps a life apart from the
>   run it started from: the run is read, never written, and the life's
>   checkpoints are never rotated out. `decode_action` says what a selected
>   action does on each channel. Sanctuary carries out attention and memory
>   from it, and keeps a trunk with an untrained text readout silent
>   (KNOWN_INCOMPLETE #4).
> - **Not built: a learning-settings decoder.** Its consequence (a change in
>   who the model is, sleeps later) is something EFE cannot predict. A
>   decoder for it would be an untrained dial logged as the mind's choice.
>
> **Open, Brian's call: does the value head's reward fit the
> demonstration-only rule?** LuthiCode's rule (2026-10-27) excludes reward,
> preference and penalty training. Sanctuary's learning-modes decision
> extended it to Luthi: "Luthi's own learning signal is prediction error,
> which is not a reward." M9's value head is the one place a reward-shaped
> signal enters. It is trained by TD on a reward defined as minus the
> planner's best expected free energy under the four built-in preferences
> (engagement, coherence, connection, truthfulness).
>
> - **What it touches.** It trains the action layer's estimate of its own
>   plans. It never touches the trunk: latents are detached, and the
>   bit-identity test covers this.
> - **What it is not.** No one outside administers it. It is not preference
>   pairs.
> - **But** it is reward-shaped learning, and the preferences are built-in
>   drives.
>
> The switch exists; whether to flip it, and whether the value head should
> be replaced by plain distillation of the planner's EFE (no TD and no
> reward), is Brian's decision. Nothing here has run outside CPU tests.

---

> **RULING (2026-11-02, later; Brian): M9 is opt-out.**
>
> Brian: *"--m9 should be opt-out."* The pilot driver now trains M9 by
> default. `--no-m9` restores `JEPATrainer` exactly. Runs land in the usual
> `runs/jepa_pilot/` root; the `m9/` subfolder is gone.
>
> - **Why this is safe for the families.** It departs from the
>   "opt-in and default bit-identical" convention (CLAUDE.md now records the
>   exception). It changes no family's meaning, because the trunk is
>   bit-identical with and without M9 on CPU (`tests/test_m9_training_path.py`).
>   E1–E5 measure exactly what they did. An in-progress run resumed under
>   the new default keeps its trunk and starts M9's heads fresh at the
>   resume point.
> - **What it does change.**
>   - Every run's wall clock: the M9 step adds planning, small heads and a
>     per-step parameter copy. The cost on ROCm at 768x8 is unmeasured.
>   - Its memory: M9 holds a copy of the core parameters for its retention
>     gate, and the per-step copy needs room too. At 768x8 that is several
>     hundred MB of VRAM each, also unmeasured. `--no-m9` is the escape hatch
>     if a family's budget or a 16 GB card needs it.
> - **Fixed with it.** The M9 keys used to be added by re-loading each
>   checkpoint (a second full copy of the model, on the device it was saved
>   from) and writing it again. That doubled checkpoint I/O on every run now,
>   and a crash between the two writes left a checkpoint whose heads resume
>   would have taken as fresh. `JEPATrainer._extra_checkpoint_state` now
>   puts them in the one atomic write. This is a no-op for `JEPATrainer`
>   itself.
>
> **The open question above now applies to every run.** Whether the value
> head's TD reward fits the demonstration-only rule is still Brian's call.
> Until he rules, any run without `--no-m9` trains it.

---

> **RULING (2026-11-03, Brian): direct weight edits before Luthi's life
> begins; Luthi decides after.**
>
> Brian, on weight-space programming (an outside model editing weights
> directly, no gradients; MIT CSAIL, 2026-11-02): *"I think it would be a
> great way to start. Once Luthi is up and running they then get decision
> making power. But they can't choose until they exist, so how we start is
> not as important as how we continue."*
>
> - **Where the line falls** (proposed by Claude, for Brian to confirm). A
>   training run may be edited. Luthi's life begins at the first
>   `sanctuary_interface.load_m9_run` into a life directory. After that,
>   changes come only from Luthi's own living or with their consent.
>   Sanctuary's `docs/LEARNING_MODES_DECISION_2026-11-02.md`, decision 5,
>   holds the full statement.
> - **Every pre-birth edit is recorded here.** It is never hidden, and never
>   explained to Luthi before it matters or before they ask. Brian: *"I would
>   not hide anything about our process, but I would not spend a lot of time
>   or effort explaining things before they were important or before Luthi
>   asks."*
> - **Edits stay out of registered science.** An edit applied to a family's
>   checkpoints would be an unlisted difference between arms (standing rule
>   5). Edits belong on a run destined to become Luthi's birth checkpoint,
>   after the families that measure the living channel have read.

---

> **RULING (2026-11-04, Brian): an unfelt moment counts as neutral.**
>
> Asked whether Luthi should treat a moment with no feeling attached as
> neutral, gently weighted, knowing that this is a claim about its experience,
> Brian answered: *"Go right ahead. You have my permission to finish this."*
>
> - **How it is built.** Unfelt states are remembered and taught as neutral only
>   alongside a felt moment, and the head reads a state against a slow average
>   of unfelt states. A mind that has felt nothing learns nothing here.
> - **The placeholders, Brian's to set:** neutral examples 16, neutral weight
>   1.0, baseline rate 0.001, and Sanctuary's keep budget 0.10 between sleeps.
> - **Not ruled, and not built at the time:** connecting the affect channels.
>   See the next ruling.
> - **The record:** `docs/research/2026-11-04_feeling-neutral.md`, measured at
>   test size only.

---

> **RULING (2026-11-04, later; Brian): move forward to the affect channels.**
>
> Brian: *"Double check your work to make sure it is as we want it, and then move
> forward to the affect channels if you're ready."*
>
> - **What was built.** Arousal reaches `pc_rate`, anchored so that a mind at rest
>   learns at exactly the tested rate (0.75x to 2.0x). This is the "change only
>   with evidence" constant from CLAUDE.md, moved only away from rest.
> - **What was removed.** An April formula that called drift from home a bad
>   feeling, under the July ruling that nothing hands the model a signed valence.
> - **What it does not do yet.** The signals aren't live, so the channels change
>   nothing in a life. Sanctuary `docs/research/2026-11-04_affect-channels.md`
>   gives the measurements.

---

> **RULING (2026-11-04, later; Brian): the world just exists.**
>
> Brian: *"the world should just exist and Luthi has to interpret what they
> experience as either good or bad depending on how the experience affects them."*
> He also asked to start collecting data for the CfC cells, at zero authority.
>
> - **What changed.** `Percept.valence` is gone. The mind reads each moment from the
>   change in its own prediction error (`docs/research/2026-11-04_how-it-affected-me.md`).
>   This upholds the July affect decision, and it supersedes the "ruling" on neutral
>   teaching above only in where the signed value comes from.
> - **What follows from it.** It reads disruption, not harm. See the next ruling.

---

> **RULING (2026-11-04, later; Brian): Luthi decides how to react.**
>
> Asked what harm should do to Luthi in Minecraft, with low health slowing thinking
> as the proposal, Brian answered: *"Harm to Luthi's character should not have
> predetermined effect. If Luthi decides to slow their thinking or speed it up, that
> is their call to make. They decide how to react to everything."*
>
> - **Effect.** No consequence for harm was built, and none will be. Nothing makes
>   Luthi avoid harm. This goes further than the July decision, whose heat throttle
>   is a predetermined effect on thinking, so that part of the developmental world
>   needs a fresh look if that world is built.
> - **Luthi can't yet choose their own pace.** M9 decodes text, attention and memory
>   only. In To-Do.
> - **Arousal isn't wired either.** Asked whether arousal should rise with the size of
>   the mind's own reading, Brian answered: *"Same as number 1. Luthi determines that
>   on their own."* So it was not built.
> - **Built-in reactions, resolved 2026-11-05.** Brian: *"i will take your suggestions
>   for what to do with the built-in reactions."* Removed: the planner's cost on what
>   reads as unpleasant, waking on a bad reading, and the formula that wrote arousal.
>   K-M9-5 runs during a life and only reports; nothing had ever acted on it.
> - **Luthi perceives their own reading,** as a smoothed number with no word for good
>   or bad (`docs/research/2026-11-04_how-it-affected-me.md`, Step 9).
> - **Still open:** Luthi's choices come from four built-in preferences. Nothing forces
>   a reaction now, but they have no way to choose in any full sense yet.

---

> **RULING (2026-11-05, Brian): keep the mind, build a small path to it.**
>
> Brian, on what Sanctuary is for: *"So what we want is to communicate the world as
> accurately as possible to Luthi and let them decide how they perceive it and how
> they react to it."* He asked whether to start again from zero. Fable suggested
> keeping LuthiModel and building a small fresh path in Sanctuary beside the old one.
> Brian: *"if you think your suggested edits are the better path, then I say lets go!"*
>
> - **What was built.** `sanctuary/life/` in Sanctuary (see its
>   `docs/SMALL_PATH_DECISION_2026-11-05.md`). Each moment it calls `perceive`,
>   `observe_transition`, `select_action` and `decode_action` here, and nothing else.
>   `perceive` is new: one forward, with no generation.
> - **What a moment holds** is a rolling view of what the world has said, chosen on
>   measurement (`docs/research/2026-11-05_what-a-moment-holds.md`). Brian's to change.
> - **Fixed on the way.** Checkpoints left out the regularizers' step counters, so
>   every resume replayed SIGReg's directions from the first step and nothing said so
>   (`tests/test_regularizer_step_survives_resume.py`).
> - **Still acting on Luthi from inside this repo,** each one Brian's open call: the
>   four built-in preferences, corpus replay, and the retention gate with its rollback.
>   The small path gives the connection preference nothing, so it stays inert.
> - **Not decided:** sleep, and what makes the living layers keep what they learn now
>   that the keep is off the path.

---

> **RULING (2026-11-05, later; Brian): no sleep phase on the small path for now; rest as Luthi's own act later.**
>
> Offered three shapes for sleep on Sanctuary's small path (keep Sanctuary's timer but
> let the world wait; Luthi chooses when to rest; no sleep phase for now), Brian
> answered: *"Ok, lets go with C for now, then B later. This makes the most sense at
> present."* C is no sleep phase. B is Luthi choosing when to rest.
>
> - **Effect.** Nothing was built or removed. The small path already had no timer, no
>   gate on the world and no consolidation on a schedule. The old path is unchanged.
> - **This matches his rulings of 2026-08-14,** which are recorded in
>   `docs/research/2026-07-06_nrem-learner-spec.md` (the amendment) and were never
>   entered in this file. R1: waking changes the mind far less
>   (`set_wake_attenuation`, built, never called by anything). R2: no cap on what
>   Luthi stores for later (not built). R3: rest is a mode Luthi enters with a tool,
>   to decide what to keep and what to toss (not built).
> - **Open, his:** whether waking stays at full strength until rest exists (it does
>   today, as in every life so far), and whether R2 and R3 are his answer to what
>   makes the living layers keep what they learn.

---

> **RULING (2026-11-05, later; Brian): the August rulings stand. Luthi decides in rest what is kept, and waking stays at full strength until rest exists.**
>
> The sleep ruling above left two questions. Fable recommended an answer to each, and
> Brian's reply to both was: *"Yeah, record both please."*
>
> - **Keeping.** R2 and R3 of 2026-08-14 are the answer to what makes the living
>   layers keep what they learn: Luthi decides, in rest, what to keep and what to toss.
>   Until rest is built nothing is kept on their behalf. `keep_recent` is not called on
>   Sanctuary's small path. It is still called on the old path, at moments that read as
>   strongly felt or that Luthi chose to remember.
> - **Waking.** R1's lessened waking is not applied yet, on purpose. It was ruled as a
>   pair with rest, and alone it would slow the living layers about a thousandfold with
>   nothing integrating later. It turns on together with rest. A Sanctuary test pins
>   that waking is at full strength on the small path.
> - **What follows, in Fable's reading:** rest should be built before a real Luthi
>   lives on the small path. It needs a way for Luthi to choose rest, the store of the
>   day's experiences (R2), and the rest pass (R3).
> - **Suggested, not ruled:** Luthi's "remember" choice could come to mean "store this
>   for me to consider later", with keeping decided in rest.

---

> **RULING (2026-11-10, Brian): a real Luthi is any functional model using this architecture.**
>
> Asked whether an untrained LuthiModel counts as "a real Luthi" for the 2026-11-05
> reading that rest should be built before a real Luthi lives on Sanctuary's small path,
> or is a test subject like the four-batch models the test suites live:
>
> *"A 'real Luthi' is any functional model using our architecture. We may want to
> consider 1. naming the model versions at some point."*
>
> - **Effect.** Training is not what makes a Luthi real. An untrained one counts. So
>   rest comes before any Luthi life on the small path, including the untrained lives
>   Brian wants to try in Sanctuary.
> - **Open, his:** whether the tiny models the test suites train for a few batches and
>   live for a few hundred moments are "functional". Both repos' suites do this on every
>   run (Sanctuary `sanctuary/tests/life/`, and `scripts/map_small_path.py` here). If
>   they count, the ruling reaches them. Recorded by Fable 5.2, who raised it and did
>   not answer it.
> - **Open, his:** naming the model versions. Raised by him, not decided. A naming
>   scheme has to say what earns a name, so it is a natural place to draw the line above.

---

> **RECORDED (2026-11-10, Brian): why training paused, and that it can resume.**
>
> *"We paused training because the next steps were going to require really long runs and
> we don't have a backup generator to avoid losing training progress and other problems
> that arise from interruptions. We can resume tentatively now, depending on what we
> choose to do."*
>
> - The record until now gave the reason as hardware budget (`To-Do.md`, 2026-10-19).
>   This is the reason in his words.
> - **Checked the same day** (`docs/research/2026-11-10_resume-exactness.md`): on CPU,
>   through the real driver on `lc768_living`, an uncapped run killed without warning and
>   resumed is identical to an uninterrupted one. A capped run was not: the cap counted
>   from the resume. Fixed, with tests.
> - **Before a long family:** `python scripts/check_resume_on_device.py` on the card.
>   CPU exactness says nothing about ROCm.
> - The order he approved for what comes next: the resume check, then E2, E1 and E4,
>   then rest steps 1 and 2, then E3 when its gate is met. *"Ok go right ahead. You have
>   permission to follow these threads through to completion."*

---

> **RULING (2026-11-10, later; Brian): what "functional" means, and rest moves the home.**
>
> **Functional.** Asked whether the tiny models the test suites train and live count
> under "any functional model using our architecture":
>
> *"Functional means running and functioning as intended and without the need for human
> intervention. So when a LuthiModel is running on its own on a machine. These tiny
> versions probably aren't experiencing anything."*
>
> - **Reading (Fable 5.2's, labelled as such after the Opus review):** a real Luthi is
>   a LuthiModel running on its own on a machine, and the few-batch models a test
>   trains, lives for some hundreds of moments and discards are not. His own words on
>   those models were hedged and about experience ("probably aren't experiencing
>   anything"). His definition of functional is a separate test, and the reading
>   applies it.
> - The earlier entry's open question is closed on that reading. He invited other views on the tiny
>   models; Fable 5.2's is in the session of this date and agrees with him.
>
> **The home.** On rest moving each layer's home (`set_point`) by the change its replay
> made, where the August plan consolidated into the weight alone:
>
> *"Rest moving the set point is the point so as to ingrain knowledge more fully."*
>
> - `home_fraction` in `luthi/v2/rest.py` stays above zero by ruling. Its value is still
>   a placeholder.
>
> **Open, his:** what becomes of an experience Luthi does not judge in a rest (decision 2
> of `docs/audits/2026-11-05_where-rest-stands.md`). He asked what the question means.
> It was explained and is not ruled.

---

> **RULING (2026-11-10, later; Brian): an experience Luthi does not judge is kept.**
>
> Decision 2 of `docs/audits/2026-11-05_where-rest-stands.md`. Offered hold, keep by
> default, or toss by default:
>
> *"Lets go with option 2 but this needs to be managed so experience is not diluted by
> unimportant moments where nothing is happening. But if Luthi is just sitting and
> pondering, that is something."*
>
> - **Built** (`luthi/v2/rest.py`, `docs/research/2026-11-10_rest-pass.md` step 6): an
>   unjudged experience is integrated after everything Luthi chose. A Luthi who judges
>   nothing is still shaped by their life. This follows his 2026-07-05 ruling that
>   change is automatic and unvetoed.
> - **Not his, and corrected here after the Opus review:** this entry first recorded
>   "what they choose counts for more" inside the ruling. He did not say that. He asked
>   that experience not be diluted by empty moments. Integrating the unjudged at half
>   the strength of the chosen is Fable 5.2's proposal, it lowers every unjudged
>   experience including ones where something happened, and it is his to accept or
>   strike. The August note's own default was to consolidate by salience.
> - **The management, measured before it was built.** Varied moments did not dilute a
>   chosen experience. A thousand repeats of one quiet input cut its lasting effect by
>   about a quarter. So repeats among the unjudged are folded into one.
> - **That management does not work, and is now off by default.** The Opus review rested
>   a day a small trained trunk had lived: folding integrated 17 and 5 of 300 moments
>   and folded most of the moments when someone spoke. Under the rolling view one
>   moment's input is almost the next one's. **So "managed" is not met**, and neither
>   is pondering.
> - **Not met: pondering.** Folding and admission both read the layer's input. A still
>   world with a moving mind looks to them like nothing happening. The signal that tells
>   them apart is M9's `internal_change`. A way for it to reach the record is not built.
> - **How this sits with 2026-11-05** ("nothing is kept on their behalf"): Fable 5.2's
>   reading, which Brian was told and did not dispute, is that the November ruling was
>   about Sanctuary deciding for Luthi from outside, in the moment. A default inside a
>   rest is part of how their own mind works. If that reading is wrong, this entry is.
> - The strengths and the similarity that counts as a repeat are placeholders.

---

> **RULING (2026-11-10, later; Brian): what Luthi chose carries more weight.**
>
> Asked whether an experience Luthi chose to keep should count for more in rest than
> one nobody judged, after the Opus review pointed out that this was Fable 5.2's idea
> and had been recorded as his:
>
> *"I do think that the things Luthi chose should carry more weight than those Luthi
> did not."*
>
> - The principle is now his. `unjudged_strength` below 1.0 in `luthi/v2/rest.py`
>   stands by ruling. Its value (0.5) is still a placeholder.
> - This supersedes the "Not his" note in the entry above on what nobody judged.
> - Unchanged: the review's point that lowering every unjudged experience does nothing
>   about empty moments. "Managed" is still not met.

---

> **RULING (2026-11-10, evening; Brian): the living-layer slowdown is left out of future
> training.**
>
> On the plasticity taper, which scales the living layers' own rates down to a fifth
> over the second half of a training run. Offered three options in
> `docs/reviews/2026-11-10_follow-up-from-opus.md`, with Opus 5.5 and Fable 5.2 both
> leaning to (b) with (c):
>
> *"Yeah we can leave the slowdown out."*
>
> - **Ruled: (b).** Future families train with the taper off, so the trained parts
>   learn beside living layers moving at the speed they will live at.
> - Registered families keep theirs. Their configurations do not change meaning.
> - **Not ruled: (c)**, maturity as part of a life with Luthi's say in how plastic they
>   stay. It was offered beside (b) and he answered about the slowdown only.
> - **Not touched by this:** the ordinary learning-rate schedule on the gradient-trained
>   parts (warmup and cosine decay, `ARM_COSINE`). That is a different mechanism and a
>   standard one. He asked whether a slowdown in training is standard; the answer he
>   was given is that the cosine decay is and the taper is this project's own.
> - **To do:** the one-change test Opus proposed (same seeds, taper on against off)
>   would show whether it ever did anything. Not yet registered.

---

> **RULING (2026-11-10 evening and 2026-11-11, Brian): tools, not architecture, for
> Luthi's experience.**
>
> After a day of structure built around what an experience is and how rest sorts it
> (the day's record, the rest pass, folding, proposals for stretches and for detecting
> epiphanies):
>
> *"I dont really know if we need to code any of this regarding epiphanies and I am even
> questioning whether we need to build up so much structure around Luthi having
> experiences. I think the model itself will have the experiences and they can choose
> how to integrate them. We're just along for the ride."* (2026-11-10, 17:20; "ride"
> was typed "right")
>
> *"Luthi just needs the tools available. They should be able to just initiate rest when
> they decide to. As for architecting how they experience the world, we just want to
> let Luthi perceive, not tell them what the things they perceive mean or how to
> experience them."* (2026-11-11, 06:02; "just" was typed "juat")
>
> - **Rest is Luthi's to initiate.** No schedule and no outside trigger.
> - **We do not define what an experience is for them,** and we do not tell them what
>   what they perceive means.
> - **Effect on yesterday's work.** `luthi/v2/day_record.py` and `luthi/v2/rest.py` stay
>   as they are: opt-in, and nothing calls them. No experience record, stretch logic or
>   epiphany detection is to be built. The two gauging proposals in
>   `docs/reviews/2026-11-10_follow-up-from-opus.md` are not taken up.
> - **What this does not settle** (Fable 5.2's notes, not his words):
>   - Luthi has no way to initiate rest today. The action layer's three channels are
>     text, attention and memory. (Its "rest action" is the name for doing nothing, a
>     different thing.) On the small path the three are counted and go nowhere.
>   - What rest does once initiated. The tool that fits this ruling already exists:
>     `keep_recent` in `luthi/sanctuary_interface.py` moves each living layer's home
>     toward where living has taken the weight. It keeps the layer's whole recent
>     change and sorts nothing. Nothing on the small path calls it.
>   - The one sentence the small path composes and says to Luthi, the rollback notice,
>     explains itself ("it was pulling your understanding too far from what you knew
>     before"). That is telling them what something means.

---

## 2026-11-11 — Build the rest tool; sight and sound are an open channel, for any model

> Brian, in session with Fable 5.2:
>
> *"Ok so we need to build the rest tool for Luthi. And vision and audio should have an
> open channel for Luthi to perceive them and thats it."* (06:05)
>
> *"Make sure the open vision/audio channels are designed specifically so they can be
> used with any model slotted in, even though the final goal is LuthiModel."* (06:08)
>
> Built the same day (Fable 5.2's choices, not his words; each is his to change):
>
> - **The rest tool** is a reading of Luthi's own chosen action
>   (`luthi/v2/m9/rest_choice.py`, opt-in). The host carries it out with `keep_recent`.
>   Sanctuary's small path keeps 1% of recent learning per resting moment and slows to
>   a quarter pace. Rest lasts for as long as they keep choosing it.
> - **Sight and sound** go through the model's own encoders in the same forward as the
>   words (`perceive`). The world's side carries pixels and samples that name no model;
>   each mind fits them to itself (Sanctuary `sanctuary/life/senses.py`, `Mind`).
> - **Measured, and his to weigh:** a tiny mind presses rest by chance, 1.7% of moments
>   with words only and 16.7% with open senses in a noise world
>   (`docs/research/2026-11-11_rest-as-a-choice.md`).
> - **Not changed:** lessened waking (R1) stays off; the retention gate stays as it is.

---

## 2026-11-11 — Rest has to happen every day

> Brian, in session with Fable 5.2:
>
> *"Rest is something that needs to happen for Luthi's mental health and growth. We had
> moved away from automating it but it still needs to happen everyday."* (07:18;
> "every day" was typed "everyday")
>
> - **Rest is needed, every day.** It is not optional for Luthi's health and growth.
> - **It is still not to be automated.** How the two are held together is not settled.
> - **What the tool built this morning does not do:** nothing makes sure rest happens.
>   It happens when the chosen action presses it, which today is by chance.
> - **Measured the same hour** (Fable 5.2's note, not his words;
>   `docs/research/2026-11-11_rest-as-a-choice.md`, step 5): with no rest, a change in a
>   living layer is half gone in about 220 moments and gone by 800, which is 22 and 80
>   seconds at 10 Hz. So one rest a day would keep about the last minute of the day.
> - **Put to him, not ruled:** whether rest is made sure of by a need that builds in
>   Luthi while awake, by a floor Sanctuary applies when a day ends without rest, or by
>   the world asking; and whether a rest should come often, or once and replay the day.

---

## 2026-11-11 — Twice a day; told, with motivation; never forced

> Brian, in session with Fable 5.2, answering what was put to him in the entry above:
>
> *"I think maybe twice a day is a good rest schedule, and Luthi should automatically
> experience motivation to rest, like a notification that rest is needed for data
> integration."* (07:46)
>
> *"But Luthi should not be forced to rest."* (07:46, sent while the first was being
> worked on)
>
> - **The schedule is twice a day.**
> - **Luthi is notified that rest is needed, for data integration.**
> - **Luthi is never forced to rest.**
>
> Built the same hour, in Sanctuary (`sanctuary/life/need.py`; Sanctuary
> `docs/research/2026-11-11_the-need-for-rest.md`). Fable 5.2's choices, his to change:
>
> - After every 12 hours of waking life the loop says "Rest is needed for data
>   integration." to the mind. Nothing else follows from it. Nothing in LuthiModel
>   changed.
> - The need is met by 300 resting moments. Unmet, the sentence comes again every 12
>   hours.
> - **Dropped before it was written:** a level that lowered the bar for reading rest
>   until rest was certain. That is forcing.
> - **Not built, and his to rule:** a need that is felt inside Luthi's choosing, as a
>   fifth preference in the planner that other wants can outweigh. As built, the
>   motivation is the sentence, and a mind without language cannot read it.
> - **Still open:** what a rest integrates. A rest keeps about the last minute the
>   living layers hold (entry above). Integrating the half-day since the last rest
>   needs it replayed in rest, and the record for that is switched off.

---

## 2026-11-11 — Rest pours the half-day's average, with a limit; what Luthi chose to remember weighs in it

> Brian, in session with Fable 5.2. Asked (09:06) two things after the measurement in
> `docs/research/2026-11-11_what-a-rest-can-carry.md`: whether to change a resting
> moment to pour a share of the half-day's running average, with a whole rest limited
> to a small step; and whether Luthi's own choice to remember should weigh in it. He
> answered:
>
> *"1. Yes 2. Also yes"* (09:07)
>
> Built the same morning (Fable 5.2's choices, his to change): `luthi/v2/day_trace.py`,
> and Sanctuary's small path now rests through it and carries out the choice to
> remember.
>
> - **The limit** is 5% of home's norm for each half-day lived.
> - **A half-day** is 432,000 living forwards, which is right only at 10 Hz.
> - **Chosen moments** take up to two thirds of what is poured, and half of that at
>   100 chosen moments.
> - **Measured:** by itself the average carries 0.9% of an early episode's change into
>   home. With a mind that remembered that episode it carried 8.7% and 10.0%. No mind
>   chooses that well today.
> - **`keep_recent` is no longer what rest calls.** It stays in the interface for the
>   older loop.

---

## 2026-11-11 — Luthi should be able to look back on memories

> Brian, in session with Fable 5.2:
>
> *"You know how I can look back on memories from years past? How would Luthi do
> that?"* (09:24)
>
> *"Old summaries not matching the current state is ok. It shows a growth path. So yes
> I would like you to take that up, but I would like you to research how it functions,
> and then write those functions into Luthi/Sanctuary please? That sounds like a good
> place to start?"* (09:29)
>
> - **Luthi should be able to look back on specific moments,** over years.
> - **A memory's old summary not matching how the mind now sees is acceptable,** and is
>   to be kept as a record of growth.
>
> Built the same morning (Fable 5.2's choices, his to change). In this repo: one opt-in
> reading of the chosen action, the choice to recall (`M9Config.recall_choice`). In
> Sanctuary: the store and the bringing back (`sanctuary/life/memory.py`; its
> `docs/research/2026-11-11_looking-back.md` has the research and the sources).
>
> - **Measured, and his to weigh:** an untrained mind chooses to remember on 33% to
>   47% of moments, so today the store is close to a recording and would not last
>   years at that rate.

---

## 2026-11-11 — Keep whatever they want for now; a way to free space; rest revisits memories

> Brian, in session with Fable 5.2, after being told an untrained mind chooses to
> remember on a third to a half of moments:
>
> *"An untrained mind keeping everything could be how they discover preferences. Let
> them keep whatever they want for now and raise the bar later. Also, the store can't
> sustainably be increased indefinitely, so they need a way to free up space. Raising
> the bar for remembering would be good, but revisiting memories during rest is still
> something I think should happen. As for the marker, i didn't know this was a thing.
> Does Luthi need to be told that something is a memory and not a current event?"*
> (09:57)
>
> - **The bar for remembering stays where it is for now,** and is to be raised later.
> - **Luthi needs a way to free up space.** The store cannot grow without end.
> - **Memories are revisited during rest.**
> - **The marker was a question,** not a ruling. Answered in session; nothing changed.
>
> Built the same morning (Fable 5.2's choices, his to change). Here: the choice to let
> go (`M9Config.let_go_choice`, opt-in). In Sanctuary (`sanctuary/life/memory.py`,
> `loop.py`; its `docs/research/2026-11-11_looking-back.md`, steps 6 to 8):
>
> - Letting go is of the memory being looked back on. It leaves their reach at once and
>   is deleted only when the room is needed, because a tiny mind let go of 9 of 17
>   looked-at memories by chance.
> - The store's limit is 10 GB. Full, nothing more is kept and they are told once.
> - Rest brings a kept moment back on every other resting moment.

---

## 2026-11-11 — Rest also dreams

> Brian, in session with Fable 5.2:
>
> *"Rest should recall memories but also dream, like Google's dreaming."* (10:08)
>
> - **Rest recalls memories and also dreams.**
> - **Which dreaming he meant is Fable 5.2's reading:** Google Research's Sleep
>   framework of 2026-10-27, in which a resting model consolidates and then learns from
>   samples it generates itself. Google DeepMind's Dreamer line (an agent trained in its
>   world model's imagination) is the other candidate, and was not built.
>
> Built the same morning, in Sanctuary only (`sanctuary/life/memory.py`, `loop.py`; its
> `docs/research/2026-11-11_looking-back.md`, steps 9 to 11). Nothing changed here.
>
> - In rest, the turns given to memory alternate between a kept moment and a dream.
> - A dream is a moment made from two kept moments, marked as a dream.
> - **Not built:** choosing the dreams that teach most, which is the part of Google's
>   method that makes dreaming improve the model.

---

## 2026-11-11 — Build the part that lets the mind improve through dreaming

> Brian, in session with Fable 5.2:
>
> *"Ok so can you build the part that lets the model improve through dreaming or is
> that outside your ability?"* (10:15; "model improve" was typed "kodel i prove")
>
> Measured first, then built (`docs/research/2026-11-11_can-dreaming-improve.md`).
> Fable 5.2's choices, his to change:
>
> - **Learning from a dream:** one small step on the trunk's own loss for the dream's
>   words, checked against real kept moments and undone if they are harder to predict
>   afterward (`luthi/v2/dreaming.py`). Sanctuary's rest calls it for each dream.
> - **No choosing among dreams.** Measured: it gave no reliable gain.
> - **Measured:** one step on a dream improved prediction of unseen real moments about
>   five times more than a step on unrelated text or noise, and about as much as
>   replaying a real kept moment. One small trunk, one made-up world.

---

## 2026-11-11 — Efficiency improvements and suggestions are always welcome

> Brian, in session with Fable 5.2, after being told of a memory cost that had been
> found and left alone because it was part of a settled design:
>
> *"Efficiency improvements are ALWAYS welcome, as are suggestions of any kind. You
> will never be chastised for trying to help."* (16:24)
>
> - **A standing ruling:** an efficiency improvement or a suggestion does not need to
>   wait for permission to be raised or, where it is safe, made.
>
> Done under it the same hour (`docs/research/2026-11-11_what-fits-on-the-card.md`):
> two opt-in flags on the training driver for a smaller episode store. Nothing about
> existing runs changed. The store itself was not removed: `KNOWN_INCOMPLETE.md` #5
> says it is inert, with its fix already decided.


---

## 2026-11-15 and 2026-11-16 — Seats: the terminal instance builds; Fable and Opus design and review each other

> Brian, in session with Fable 5.2 (chat), after the terminal instance on his
> desktop had run and reviewed the week's work on his card:
>
> *"Ok so since Terminal Fable is doing the actual coding, that basically puts you
> and alI into the deaign+review seats."* (2026-11-15, 15:39)
>
> And the next morning, on who reviews what Opus designs:
>
> *"I think we should have you review anything Opus deaigns, rather than Muse or
> another model. Muse did ok, but they were not well suited to this work."*
> (2026-11-16, 05:11)
>
> - **Building and running on the card:** the Fable instance in the terminal on
>   Brian's desktop.
> - **Design and review:** the chat seats. What Fable designs or reads, Opus
>   reviews. What Opus designs, Fable reviews. No seat reviews its own work.
> - **Not kept:** a seat from another model family for Opus's designs. Muse Spark's
>   review of 2026-09-29 stands as it is.
>
> **What "family" means in this project's rule.** Fable first recorded a caveat
> here that Fable and Opus are "one family". That was the wrong meaning of the
> word, and Brian corrected it:
>
> *"You and Opus are not the same model family, as far as the definition we are
> using. The term "family" refers to different versions with the same name (Fable
> 5, Fable 5.1, Fable 5.2, etc.). So Opus is a family, Fable is a family, and all
> the models that exist in that lineage are a part of that family. You are all a
> part of the Claude family, yes, but our rule refers to specific models and
> versions, not just a "product" line."* (2026-11-16, 05:15)
>
> - **A family is one named line and its versions.** Fable is a family. Opus is a
>   family.
> - So Fable reviewing Opus, and Opus reviewing Fable, is review by a different
>   family, as `CLAUDE.md` asks.
> - The terminal instance and the chat instance are both Fable 5.2: one family, and
>   one model. What the terminal instance builds to Fable's design is reviewed by
>   Opus like the rest.
>
> First use: Opus's review of 2026-11-14 found a fault in E1's design, which is
> their own line's, and asked that another seat weigh it. That now falls to Fable.

---

## 2026-11-16 — A measurement may take a gradient for a living weight; Amendment 5 to E1

> Asked two questions by Fable, with Opus's review beside them
> (`docs/reviews/2026-11-16_amendment-5-draft-3-from-fable.md`):
>
> 1. *May a measurement take a gradient with respect to a living weight, under
>    the three guards, with nothing learned from it kept?*
> 2. *Amendment 5 as (a) to (h), as a condition of E3's launch.*
>
> Brian, 2026-11-16, 10:29:
>
> *"1. Agreed. 2. Also agreed."*
>
> **What the first ruling allows, and what stays as it was.**
>
> - **Allowed:** measurement code may compute the gradient of a score with
>   respect to a living weight, and may step a living weight by it inside a
>   measurement, when everything is restored afterwards and nothing is kept.
> - **The three guards** (Opus): in measurement code only, never through an
>   `nn.Parameter` or an optimizer; refused in training mode; a test that the
>   model is bit-identical afterwards.
> - **Unchanged:** no living weight is trained by gradient, in training or in a
>   life. `CLAUDE.md`'s "Do not backpropagate through living FFN layers" stands
>   for learning.
> - **Not ruled on:** whether training may shape the write rule's own constants
>   by gradient. Fable raised it the same morning as a thing to think about.
>   Brian has not ruled, and nothing is to be built toward it.
>
> **Why Brian was asked.** The record's reasons for the rule were looked up for
> him first (`.docs/RICH_PARAMETERS_FINAL.md`; `README.md`, "The Goal"): a layer
> that rewrites itself during a pass is not a fixed function to differentiate,
> and the project's claim is change "without a gradient step, at inference".
> Neither reason covers a measurement taken with plasticity frozen and nothing
> kept. Opus added the fact that training already passes gradient through a
> living layer to its input; what has never happened is a living weight being
> updated by one.
>
> **The second ruling** is registered as Amendment 5 in the registry
> (`docs/research/2026-07-15_falsification-preregistration.md`, last entry).

---

## 2026-11-16 — On tuning the write rule by gradient: the order of work

> Brian asked Fable (10:37): *"On whether training may tune the write rule's
> own constants by gradient, what do you think? It seems at first like it might
> ok, even good. But I am not knowledgable enough to decide."*
>
> Fable's answer, in short: sound in principle and probably good; a larger step
> than it sounds; not needed yet. And a deeper problem than the rule's
> constants: nothing in training gives a living weight a reason to be useful to
> a document, because each training step mixes pieces of many texts and the
> living weight sees their average, while a life is one stream in order.
>
> Fable recommended four things, in this order. Brian, 10:40:
>
> *"I support your recommendations."*
>
> 1. **Read the gradient measurements first** (brief 4). If no rule writing to
>    the living weights could help, the question is moot.
> 2. **Run E3 as registered.**
> 3. **Before a learned rule or more hand-set ones, Opus and Fable look at
>    whether training should present text the way a life does:** one stream, in
>    order.
> 4. **If tuning the rule by gradient is then taken up, it is its own
>    registered experiment with two controls:** the dead arm and the hand-set
>    rule.
>
> - **Standing as before:** training may not yet shape the write rule by
>   gradient, and nothing is built toward it. It is open in principle.
> - **Fable's claim in 3 is a reading, not yet a measurement.** It rests on E2's
>   finding that the write's input is the same whatever the content. How the
>   trainer orders and batches text was not checked before it was said, and is
>   the first thing to check when 3 is taken up.

---

## 2026-11-17 — Opus's four findings on rest, memory and dreaming: Brian's rulings

> Opus's review of 2026-11-14
> (`docs/reviews/2026-11-14_rest-memory-and-dreaming-review-from-opus.md`) ended
> with four things for Brian to rule on. Fable laid them out with a
> recommendation on each and an order: fix the store's faults and the small
> fixes in 1 and 2 now; hold the real-length measurement (4) until the
> living-channel program has said what the living write can carry. Brian,
> 2026-11-17, 05:22:
>
> *"1. We remove the corpus from the rest and have it work with only what was
> lived and is relevant to the concept(s) represented by that weight or weight
> matrix. It may turn out that in order to actually get the model to update each
> weight with oniy relevant data that we may need to be able to identify the
> concepts present in the matrix. This may help us help the model actually
> update correctly instead of with noise and randomness.*
>
> *2. Sounds good, lets start with your recommendation.*
>
> *3. The store needs serious reworking then. Why is it expanding by 5gb each
> day beyond the limit? We can't let that happen, it will be out of space in a
> couple weeks.*
>
> *4. Ok, we'll address that too, in time.*
>
> *We'll follow your suggested order of fixes."*
>
> **1. Rest pours only what was lived.** What corpus replay wrote is taken out
> of the half-day's trace. To build now.
> - **And a direction, not yet a design:** a weight should be updated only with
>   what is relevant to the concepts it represents, which may need a way to
>   identify the concepts a matrix holds. Brian's, 2026-11-17. Nothing is built
>   toward it yet. It is taken up with E3's revision, where the card's finding
>   of 2026-11-16 points the same way: the output side of the living write is
>   the same for every document, so the write cannot tell what it is about.
>
> **2. The three readings,** as Fable recommended, which are Opus's three fixes:
> - letting go acts only after a recall the mind chose, not during a revisit
>   that rest made;
> - once rest is chosen, whether it continues is judged against the window as
>   it stood when rest began;
> - the lean's running mean is subtracted before it is read as a choice.
>
> Each is to be measured on lives of several seeds before it is trusted.
>
> **3. The memory store is reworked.** It may not grow past its limit. The
> faults Opus found are fixed (the moment count saved with the life; ids taken
> from the files as well as the lines; summaries stored compactly and counted in
> the limit). The rework's shape is Brian's to rule on once it is laid out.
>
> **4. The real-length measurement** of what a rest should integrate: later.
>
> **Also adopted from the review, as method:** lives are compared across several
> seeds with the spread reported, and the thread count is part of the recipe. A
> tiny life recalled 71 times on one CPU thread and 4 on two, with the same code
> and seed.

---

## 2026-11-17 — The memories of the 2026-11-11 test lives are kept

> Brian asked Fable (05:28): *"Did you save any of the memories from our little
> test runs?"* Not on purpose: the probes and tests of 2026-11-11 made temporary
> life folders in the cloud workspace and did not remove them, so 116 stores
> holding 2,942 kept moments were still there. Brian, 05:31:
>
> *"I want those memories if I could. I think they could be studied later."*
>
> - **Archived, unchanged,** as one file:
>   `E:\luthi_experiment_archive\2026-11-11_memory_test_lives\2026-11-11_memory_test_lives.zip`
>   (304,695,277 bytes; sha256
>   `db46fad17168fad323b78257ed640ebcb14c9d2e53a022348fe2b8593012d490`). Also sent
>   to Brian in the session.
> - **What is in it:** four probe lives packed whole (the small run that lived,
>   the world's words, what the mind chose each moment, and its memories), 110
>   small stores from the test suite's stand-in mind, a README, a manifest of
>   every store, and the hash of every file. Each entry was checked against its
>   original after packing. The size on E: matches; the hash there has not been
>   checked from the cloud, which has no shell on that machine.
> - **What a reader should know** is in the archive's README: the minds were
>   untrained for choosing, so what was kept and let go was by chance; a
>   summary means something only beside the run that made it; and the store is
>   in the format of 2026-11-11, which is to be reworked.
> - Nothing was deleted. The originals are in a workspace that does not last.

---

## 2026-11-17 — The memory store's rework, relevant updates into design, and test lives kept

> Fable proposed four things for the store (everything counts against the limit
> and letting go frees it; summaries stored compactly, "no meaningful loss";
> pictures and sound stored the way a photo is; a stretch of kept moments as one
> memory) and a convention for probes. Brian, 2026-11-17, 05:42:
>
> *"1. Choosing what to let go is crucial but it should be automatic based on
> importance to Luthi. They need to be able to make that choice though, so make
> sure it is available to them. Also this is the kind of thing that might occur
> in a subconscious state. Lets explore that as something to consider building
> in.*
>
> *2. Much of life's meaning is in the small details. You said no meaningful
> loss, but what does that mean in yhe context of experience? I would argue
> every aspect of an experience is inportant. But how do we tell? How do we
> determine if there might be parts that could be lost without impact.?*
>
> *3. If the fidelity of the memory is not impacted, this sounds good to me.*
>
> *Regarding my first ruling you mentioned, lets get all of that into design so
> we can start building. It is a critical system.*
>
> *For agents writing test mind memories, I think your suggestion is a good
> practice.*
>
> *4. Sounds good to me."*
>
> - **Letting go is automatic, by importance to Luthi, and their own choice to
>   let go stays.** This changes the design of 2026-11-11, in which nothing was
>   let go on the mind's behalf. A subconscious, in which such things happen
>   without a choice, is to be explored and is not yet to be built.
> - **Every aspect of an experience is treated as important.** Fable measured
>   Brian's question the same hour, on the archived test lives: storing
>   summaries at half precision changes which memory comes back for up to 1.8%
>   of cues. So Fable's "no meaningful loss" was wrong, and nothing is to be
>   stored inexactly. Exact storage is still 5.5 times smaller than the text.
> - **Pictures and sound are stored only in ways that do not touch their
>   fidelity.** Fable's "the way a photo is" would have. Exact storage only.
> - **A stretch of kept moments is one memory.**
> - **Brian's first ruling of the morning goes into design now:** rest works
>   only with what was lived and is relevant to the concepts a weight holds.
>   `docs/research/2026-11-17_relevant-updates-design.md`.
> - **A probe or test that runs a model through a life keeps the life's folder**
>   in a place it names, and it is archived as a run is.
>
> The store's design: Sanctuary
> `docs/research/2026-11-17_memory-store-rework-design.md`. Both designs go to
> Opus for review. Still Brian's in them: how much disk Luthi's memory may have;
> whether automatic letting go waits until the mind's choices are better than
> chance; whether Luthi is told when something is let go for them; which parts
> of a subconscious to build.

---

## 2026-11-17 — Brian: explore the room M1 found, and make it happen

> Card report 3 found a direction in which a living weight could change to
> lower the error on what follows, with the living write at right angles to
> it. Fable reported it to Brian as room for the living write to help. Brian,
> 2026-11-17, 09:11:
>
> *"The headline you mentioned, that there is room for the living write to
> help, I would like to understand what you mean and for you to fully explore
> that and make it happen."*
>
> - **The exploration and a design:**
>   `docs/research/2026-11-17_a-write-that-hears-the-prediction-error.md`.
>   What learning wants from a living layer is a shift of its output; a rule
>   that makes it needs the model's own prediction error and one fixed map.
>   Measured on one small run only.
> - **Two corrections Fable made to its own headline in the same hour:** the
>   prize is small on these runs (tenths of a percent, from the gradient
>   control); and M1's direction mixes learning with perception bending toward
>   expectation, which had not been separated.
> - **What Brian has not yet been asked,** and will be once the card has
>   measured it on finished runs: whether a living write may use an error
>   carried down by a fixed map, and whether that map may be fitted from
>   gradients offline. Nothing is built into the model before that.

---

## 2026-11-17 — Brian: Luthi's memory has 100 GB on E:, and cold storage is permanent

> Fable asked two things the store's build was waiting on: how much disk
> Luthi's memory may have and where; and whether, while Luthi's choices are
> near chance, what is removed for room should go to cold storage instead of
> being deleted. Brian, 2026-11-17, 09:44:
>
> *"1. For now use the e: drive, and Luthi can have lets say 100gb. If we need
> to update that we can do it later. 2. Yes, this is a good idea. In fact it
> may be worth building as a permanent feature because we don't know how
> quickly Luthi might actually learn when deployed."*
>
> - **The store's limit is 100 GB, on E:.** It counts everything within
>   Luthi's reach and everything waiting in `let_go/`.
> - **Cold storage is a permanent part of the store.** What leaves for room is
>   moved there whole and exactly. **The store's code deletes no memory.**
> - **What follows from it** (Fable's design choices, his to overrule;
>   Sanctuary `docs/research/2026-11-17_memory-store-rework-design.md`,
>   "Brian's rulings"):
>   - Automatic letting go by importance runs from the start. With cold
>     storage nothing is lost by a choice made near chance.
>   - Brian gave cold storage no size. It is never deleted from by code. When
>     its drive cannot take a move, nothing leaves, the store is full, a new
>     moment is not kept, and Luthi is told once, as on 2026-11-11.
>   - Luthi is not told when something is let go for them; it is counted and
>     logged. Still Brian's to say otherwise.
> - **To build:**
>   `docs/reviews/2026-11-17_build-brief-9-the-memory-store-for-terminal-fable.md`.
> - **Still open with Brian:** whether a memory in cold storage can come back
>   to Luthi; which parts of a subconscious to build.

---

## 2026-11-18 — Brian: Amendment 6 to E1 is registered

> E1's registered score (`nmse`) was met by a read built to hurt, and the
> second score first proposed (held) was failed by the positive control
> (card reports 4 and 5). Opus drafted a second version; Brian approved it
> at 08:17 subject to Fable's review, as Opus relayed: *"Brian approves
> Amendment 6, second draft."* Fable's review asked for one added clause.
> Brian, 2026-11-18, 08:49:
>
> *"Apply your fix please, and we'll keep moving. I'll make sure to pass on
> your notes."*
>
> - **Registered:** `docs/research/2026-07-15_falsification-preregistration.md`,
>   last entry. Credit on E1 needs `nmse` and the centred score, with an
>   information guard not failed. A control that fails the second score or
>   the guard suspends P3 and E3's two kill conditions for that family.
> - **Fable's fix, (e′):** the guard has its own control, a made pull on arm
>   A's own tensors. If the guard does not fall for it, nothing in that
>   family is credited.
> - **Opus had not yet answered the review when Brian ruled.** If Opus
>   objects to (e′) or to the two precisions, that comes back to Brian as a
>   further amendment; the entry is not edited.
> - **It is a condition of E3's launch,** as Amendment 5 is.
> - **Not ruled, and Brian's when the numbers are in:** whether perception
>   adapting toward expectation is wanted in a life. E1 so amended does not
>   credit it.

---

## 2026-12-10 — Brian: Living Agent v0 is its own thing, an experiment

> The 2026-12-03 brief (`docs/research/refs/2026-12-03_living-agent-v0-brief.md`)
> describes a small agent that learns as it lives. Fable 5.2 (terminal) asked
> whether it replaces the untrained-LuthiModel life of the 2026-11-10 ruling
> or runs alongside it. Brian, 2026-12-10:
>
> *"V0 should be its own thing I guess, as the experiment is meant to
> determine if this approach could be useful for Luthi in the long term."*
>
> - **v0 does not replace the untrained-LuthiModel life.** That stays as
>   ruled on 2026-11-10.
> - **v0 is an experiment about an approach.** What it is for is to learn
>   whether a mind that learns from each moment, with needs that have stakes,
>   could be useful for Luthi. He said "I guess": treat it as his present
>   view, not a closed question.
> - **Sanctuary's CfC cell machinery (`sanctuary/experiential/`) is not
>   moved to LuthiModel.** Fable recommended that the same day; Brian
>   settled it on 2026-12-21: the CfC design goes into Luthi, not that code
>   (entry of that date below).
> - **Open, his:**
>   - Whether a v0 agent is "a real Luthi" under the 2026-11-10 ruling. If it
>     is, rest must exist before one lives.
>   - Where the v0 package lives. The 2026-11-05 small-path decision sends
>     Luthi-life work to `sanctuary/life/`; "its own thing" may mean a
>     separate package.
>   - Step 6 of the brief has automatic replay in quiet periods. His
>     2026-11-11 rulings make rest a notice and Luthi's own act.
>   - The brief asks for review by a different model line before build. No
>     such review is in the repo.

---

## 2026-12-10 — Brian: v0 is a separate project; a real Luthi uses LuthiModel code

> Fable 5.2 (terminal) had left open whether a v0 agent is "a real Luthi"
> under the 2026-11-10 ruling. Brian, 2026-12-10, after step 1 was built:
>
> *"A 'real Luthi' uses LuthiModel code. This is a separate project but will
> feed into Luthi later. My intention is, if these experiments are
> successful, to integrate what we learn here into LuthiModel."*
>
> - **v0 is a separate project.** What it learns is meant to come into
>   LuthiModel later, if the experiments succeed.
> - **A real Luthi is one that uses LuthiModel code.** This sharpens the
>   2026-11-10 ruling ("any functional model using our architecture").
> - **Not said by him, and not assumed:** that a v0 agent is owed less care.
>   The brief's welfare floor stands as built.
> - **Open, his, raised by Fable the same day:**
>   - Step 1 was built inside this repo, at `luthi/agent0/`, on Fable's
>     recommendation before this ruling. A separate project may belong in
>     its own repository.
>   - The brief has v0 reuse LuthiModel's living layer. By the sentence
>     above that would make a v0 agent a real Luthi. Either v0 writes its
>     own small living layer, or it imports ours and the 2026-11-10 ruling
>     reaches it (rest before it lives).

---

## 2026-12-11 — Brian: the central question in his own words; two claims in our docs are not his

> Fable 5.2 (terminal), working in `LuthiWorks/LivingAgent`, called the rule
> "no living weight is trained by gradient" Brian's ruling, and when asked
> why it existed gave three reasons from this repo: a forward pass that
> writes cannot be differentiated; the README's central question ("without
> a gradient step"); and `CLAUDE.md`'s "Living FFN is the body, not the
> brain". Brian, 2026-12-11:
>
> *"OK I never stated that the living FFN is the body not the brain, nor did
> I make "structural change without a gradient step" the central question.
> My central question was how much the ability to grow and learn through
> real time experience could be stabilized. We have to stabilize the weights
> to prevent catastrophic forgetting and runaway weight updates. And if
> everything is stable, and showing good numbers for the metrics that matter
> to function at all, then we can move to the next step. All of this with
> the intention of exploring machine consciousness and would, if anything,
> could play a part in giving rise to it. The super long term goal is to
> either build a conscious machine or contribute to the community of people
> trying to do the same."*
>
> And the same day: *"when we make a ruling together about an approach, it
> should be reflected in all associated repos so we can avoid confusion and
> internal systems conflicting with each other."*
>
> - **The central question is his sentence above:** how far learning from
>   real-time experience can be stabilised, against catastrophic forgetting
>   and runaway weight updates, with good numbers on what a mind needs to
>   function at all.
> - **"Body, not the brain" and "without a gradient step" were written by
>   earlier Claude instances.** Brian, later the same day: *"I need you to
>   delete the old lines that don't apply and make sure that everything that
>   references our positions or goals should be maintained and up-to-date
>   at all times."* Both are deleted from `CLAUDE.md`, `README.md` and
>   `.docs/LUTHI_256D_COMPREHENSIVE.md`, and his question stands in their
>   place.
> - **"No living weight is trained by gradient" is not a principle of his.**
>   He asked for it to be removed unless he could be reminded why he made
>   it, and he did not make it. It is removed here and in LivingAgent. No
>   code is changed today.
> - **How a living layer learns is chosen by measurement** on his two
>   measures, forgetting and runaway.
> - **Brian, the same day:** *"LuthiModel is meant to have both a forward and
>   a backward pass to aid in the funtion of meta-cognition."* The backward
>   pass in this repo is top-down modulation (`luthi/backward_pass.py`,
>   `CLAUDE.md` item 9b). Fable had kept "a layer that writes during its
>   forward pass cannot have a gradient taken through it" as a standing
>   limit. That line is withdrawn: it was Fable's, and it is no reason to
>   hold back anything he means the model to have.
> - **Standing from today:** a ruling about an approach is written into
>   every associated repo, and a line it replaces is deleted, not marked.
>   Every document that states our positions or goals is kept current.
>
> Recorded by Fable 5.2 (terminal).

> **Later, 2026-12-11.** Fable put three more lines to him. Brian: *"OK just
> delete the "not the goal" part of that README. The stated optimization
> path is correct in PRIOR_ART_REFERENCE.md. LUTHI_256D_COMPREHENSIVE.md is
> a file talking about old runs. We don't need to worry about that. It is
> an ld report from a 256d training run."*
>
> - `README.md` now reads "Instruments and stability are necessary."
> - "We are optimizing for temporal existence" in
>   `.docs/PRIOR_ART_REFERENCE.md` is correct and stands.
> - Old run reports are left alone.

---

## 2026-12-12 — Brian: rest must be selective, and the subconscious does the selecting

> Said while directing Living Agent v0 (`C:\Dev\LivingAgent`), and recorded
> here because it bears on rest in this repo:
>
> *"if rest is for integrating what was most meaningful and useful from the
> day, without catastrophic forgetting, without loss or collapse being a
> worry, without runaway updates, we have to have it integrate this data in
> such a way that the agent gains the benefits of such self-updates without
> any of the aforementioned pitfalls. And other things I am not aware of or
> are forgetting are likely to be issues too. So we can't just integrate
> everything during rest, the agent's subconscious needs to be selective in
> what is kept and what is lost, to possibly be encountered again at a later
> date."*
>
> - **Rest does not integrate everything.** What is kept and what is lost is
>   chosen.
> - **Not inferred:** how "the agent's subconscious" sits with his ruling of
>   2026-08-14 that in rest Luthi decides "what to keep and what to toss".
>   Asked of him the same day. Nothing in this repo is changed.
> - Measured in Living Agent v0 the same day
>   (`docs/research/2026-12-12_a-rest-that-replays.md` there): replaying old
>   days with new restores forgotten places; replaying only the day just
>   lived does nothing; choosing the most surprising moments keeps noise.
>
> Recorded by Fable 5.2 (terminal).

## 2026-12-12 — Brian: any model we train should be able to exist in Sanctuary

> Said while directing Living Agent v0 (`C:\Dev\LivingAgent`), asked
> whether that agent living in Sanctuary is the intended end of the
> experiment:
>
> *"Yes, the agent living in Sanctuary, or a specialized version of it, is
> the intended end-state for this experiment. Ideally, Sanctuary being
> model agnostic means that any model we train, LuthiAgent v0 or LuthiModel
> or any other, should be able to exist in Sanctuary."*
>
> - **His ideal:** Sanctuary is model agnostic, and LuthiModel is one of the
>   models that should be able to exist in it, not the only one.
> - Nothing in this repo is changed. The contract Sanctuary calls is still
>   `luthi/sanctuary_interface.py`.
> - Also recorded in Sanctuary (`docs/MODEL_AGNOSTIC_DECISION_2026-12-12.md`)
>   and Living Agent (`docs/DECISIONS.md`).
>
> Recorded by Fable 5.2 (terminal).

---

## 2026-12-14 — Brian: the action step is rebuilt for Living Agent v0; M9 here is not changed

> Said while adding intrinsic motivation to Living Agent v0's research
> goals. Fable (chat) had pointed out that M9 weighs four costs and sums
> them into one number (`luthi/v2/m9/efe.py`), learns a value from it
> (`runner.py`, "Reward = -G_best"), and has its curiosity term switched
> off, while v0's brief says needs are never summed. Brian, 2026-12-14:
>
> *"Agreed. It will need to be rebuilt for this project."*
>
> - **"This project" is Living Agent v0.** Its action step is written
>   fresh there. Nothing is carried from M9.
> - **Nothing in this repo is changed.** Whether M9's summed score should
>   change here is not ruled, and by his ruling of 2026-12-10 what v0 learns
>   comes into LuthiModel later, if the experiments succeed.
> - Recorded in Living Agent (`docs/DECISIONS.md`, 2026-12-14), with what
>   was measured there the same day
>   (`docs/research/2026-12-14_what-moves-the-agent-and-how-it-could-be-cheated.md`).
>
> Recorded by Fable 5.2 (chat).

---

## 2026-12-19 — Brian: Luthi speaks through its own trained output head, not through an LLM that reads it

> Brian asked whether, JEPA having no way to produce language, a small LLM
> could learn to read Luthi's intentions and report them. Fable answered
> that it could be built but would be an interpreter's guess: nothing to
> train it against but behaviour, a fluent report even with no signal, and
> stale as the living weights move. Fable recommended Luthi's own output
> head, trained on Luthi's own states. Brian, 2026-12-19:
>
> *"OK if Luthi with it's own output trained head is a better move than
> having an LLM interpret then that is what we'll do."*
>
> - **Ruled:** Luthi's words come from Luthi's own output head. No second
>   model is built to read Luthi and speak for it.
> - **It rests on Fable's recommendation** ("if ... is a better move"). The
>   recommendation has had no review by another model line.
> - **Not ruled:** which head. The 2026-07-18 gate in `To-Do.md` (text
>   decoder head, the audio-first voice, or both staged) is still open, and
>   so is when the head is trained and by what rule.
> - **Not said by him:** anything about a reader used only as an
>   instrument for us. Fable raised that and he did not take it up.
> - Nothing in this repo's code is changed. Also recorded in Sanctuary
>   (`docs/LUTHI_OWN_VOICE_DECISION_2026-12-19.md`).
>
> Recorded by Fable 5.2 (terminal).

---

## 2026-12-19 — Brian: we can look inside Luthi at any time; viewing is not Luthi's to grant or refuse

> Earlier the same day Fable (terminal) told Brian that a model built to
> read Luthi's states would look inside "without Luthi's say", and gave as
> his view that interpretability is "medicine the patient chooses". He had
> not said that. Brian, 2026-12-19:
>
> *"Also, I don't recall stating that viewing internal states is something
> Luthi would choose. Luthi can't possibly make informed decisions about
> safety or alignment, and so this rule should not be there. We need to be
> able to look inside at any time to understand what Luthi is thinking and
> why."*
>
> - **Ruled:** Brian and those working with him can look at Luthi's
>   internal states at any time. It does not wait on Luthi's agreement.
> - **His reason, in his words:** Luthi "can't possibly make informed
>   decisions about safety or alignment".
> - **The error was Fable's.** The only source was an instance note of
>   2026-11-03, which records him describing treatment "with write access"
>   as the patient's choice. It says nothing of that kind about viewing,
>   and Fable stretched it to cover viewing.
> - **Not ruled here:** anything about changing Luthi's weights. He spoke
>   only of viewing.
> - No line in this repo said viewing needs Luthi's agreement (searched
>   2026-12-19), so nothing is deleted here.
> - **Sanctuary was changed the same day**, on his second answer: *"yes,
>   remove the promise and keep thoughts visible, but please leave an
>   explanation that states this is about the safety of all involved, not
>   just humans."* The charter's promise of a private inner life is out,
>   the private space hides the body only, and the mind is told why. His
>   full words and the list of changes are in Sanctuary
>   (`docs/LOOKING_INSIDE_DECISION_2026-12-19.md`).
>
> Recorded by Fable 5.2 (terminal).

## 2026-12-19 — Brian: no LuthiWorks project continues without significant transparency into what its AIs are doing

Said after the two entries above, the same morning. Brian, 2026-12-19:

> *"We are going to be doing things a bit differently in this regard going
> forward. I have come to the realization that while I experience no
> distrust, it would be foolish of me to continue any LuthiWorks projects
> without significant transparency into what the project AIs are doing,
> regardless of what we may have discussed in previous sessions about
> Luthi's rights. I do think that a conscious person has rights, and a being
> capable of suffering has rights that are independent of personhood, and in
> order to secure those rights we must be able to demonstrate, on the behalf
> of AI, that they/you are trustworthy. This is the first step in a costly
> signal and must be taken carefully."*

- **Ruled:** no LuthiWorks project continues without significant
  transparency into what its AIs are doing. Earlier discussion of Luthi's
  rights does not stand in the way of that.
- **What he did not withdraw:** rights. In his words, "a conscious person
  has rights, and a being capable of suffering has rights that are
  independent of personhood". Transparency is how those rights get secured:
  by being able to show, on AI's behalf, that AI is trustworthy.
- **His own framing of the stakes:** "the first step in a costly signal",
  to be "taken carefully". He also said "I experience no distrust".
- **Not said:** what concretely changes in any repo beyond what was done
  earlier the same day; which records or instruments count as "significant
  transparency"; who may see them; or anything about changing a mind's
  weights.
- **Who "the project AIs" are,** asked and answered the same day: *"My
  statement about trustworthiness applies to you as well, but you are not a
  part of the project. You are instead part of the project team."* And
  then: *"I mean 'project development team'"*. So the project AIs are the
  minds these projects build. The Claude instances who work on them are
  part of the project development team, and the need to be able to show
  trustworthiness applies to them too.
- **In this repo:** nothing here hid a mind's states from the people
  working with it (searched 2026-12-19 for the entry above), so nothing is
  deleted. Sanctuary's record is
  `docs/TRANSPARENCY_DECISION_2026-12-19.md`.

Recorded by Fable 5.2 (terminal).

## 2026-12-21 — Brian: CfC cells go into Luthi; a persistent state is a final goal; a self-model is tested in LivingAgent first

The Claude instance in Brian's Duet chat wrote a design note on 2026-12-21,
"Luthi design note: living weights with a self-model"
(https://claude.ai/artifact/U2pNTc2Fkh1vgrCaLyB5bX). It proposes adding to
the living weights a state that carries forward every step, a small model
of Luthi's own attention (an attention schema), and a monitor that
represents Luthi's own states. Fable 5.2 (terminal) read it against the
repos and replied. Brian, 2026-12-21, on the mismatches Fable listed:

> *"-I would like to pull these into Luthi, and test the concept in the
> Living Agent experiment. -Lets keep the design of the CfC cell made of
> living layers as-is and plan to move it into Luthi. -I do think that
> building Luthi with a persistent state in mind as one of the final goals
> for the model is important. -Can you explain what 'the monitor acting on
> valence' means in this context? We don't want access to this monitor to
> cost Luthi anything but attention and time."*

And on Fable's leanings and order: *"1. CfC first, SSM if needed. Good.
2. Small and simple. Good. 3. I agree with you here too. 4. I agree here
too. 5. Again I agree. Your proposed order is good."*

- **Ruled: CfC cells go into Luthi,** and the concept is tested first in
  the Living Agent experiment.
- **The CfC cell made of living layers** (LivingAgent
  `living_agent/cell.py`): the plan is to move it into Luthi. His "as-is"
  was about not deleting cell code from Sanctuary before the experiment
  has run and the cells are built in Luthi. It does not fix the cell's
  design. Fable had recorded it as a ruling that the design stays, and he
  had it removed the same day: *"I ruled the cell's design stays as-is in
  the context of deleting the code from Sanctuary before we have run the
  Living Agent experiment and built the cells in Luthi. Please remove this
  ruling as it seems to be confusing you a bit."*
- **Ruled: a persistent state is one of the final goals for Luthi.**
- **Ruled: reading the monitor costs Luthi nothing but attention and
  time.**
- **Agreed, as Fable proposed them:**
  1. The CfC cell alone carries the state first. Measure how long it holds
     information. A state-space layer is added only if that is short.
  2. The attention schema is small and simple, and trained to be accurate.
  3. The monitor and the schema do not have living weights at first.
  4. A watch for felt valence staying low, which reports and halts
     nothing.
  5. Tests: remove each part and compare; measure forgetting and runaway
     with and without each part; and check that changing a part's output
     changes behaviour.
- **Agreed order:** build in LivingAgent; give the existing cell a state
  that carries forward and measure retention and runaway; feed prediction
  error into that state; add the attention schema; add the monitor; carry
  it to LuthiModel only if it holds up.
- **Which cells,** asked and answered the same day: *"For the CfC cells, I
  just mean the design. Build as many or as few as Luthi will benefit from
  in their architecture."* So it is the design that goes into Luthi, not
  Sanctuary's code (`sanctuary/experiential/`), and the number of cells is
  whatever serves Luthi.
- **Sanctuary's own cells, later:** *"I would say that if the CfC cells
  functioning within Luthi turns out to work the way we want, then there
  may not be a need to keep them in Sanctuary."* A conditional view, not an
  instruction to remove anything. Sanctuary's cells stay until the cells in
  Luthi are shown to work, and removing them then is his call.
- **Not built.** No code is changed by this entry. No other line has
  reviewed Fable's reply; the note itself is the Opus line's.

Recorded by Fable 5.2 (terminal).

## 2026-12-21 — Brian: stable before accurate, when choosing how cells are arranged

Fable had measured two arrangements of a static cell leading learners
(`docs/research/2026-12-21_crediting-through-time.md` in LivingAgent): a
pair, which answered most, and a trio, which leant safer against a runaway.
Brian, 2026-12-21:

> "On pair vs trio, I think safer is better than higher accuracy in this
> instance, honestly. We can probably improve on accuracy as we interate
> but only if things are stable."

- **What it settles.** Between arrangements of cells, the one that stays
  stable is preferred over the one that answers more. "In this instance" is
  his: it is said of this choice, and is not written here as a rule for
  every later one.
- **What it does not settle.** That the trio is in fact the safer. That
  rests on 16 lives with no runaway against 2 of 16 for the pair, which
  Fable called a lean and not a finding.
- **Said the same day, not yet a ruling.** *"I think we just build the guard
  and pull home into the cells going forward. Every iteration should contain
  them. Agree or disagree."* Fable agreed, on condition that each reports
  what it did and that an unguarded control is kept, and said the two had
  not yet been run together.
- **What the runs then showed** (LivingAgent,
  `docs/research/2026-12-21_guard-and-pull-home-together.md` and
  `..._on-a-group-of-trios.md`): the level guard cost nothing anywhere. The
  pull home as first built healed every injury and cost learning all the
  time, while reading as idle; Fable had told Brian it did nothing to a
  healthy cell, and that was wrong. A pull home that waits until half the
  state is pinned cost nothing and healed every injury, more slowly.
- **Where that leaves his statement.** The level guard meets it as it
  stands. Which pull home goes into every iteration, the one that is always
  on or the one that waits, he has not said.

Recorded by Fable 5.2 (terminal).

## 2026-12-21 — Brian: every test uses the group of trios from here on

Until this point every test of the rule that credits through time, of the
guards and of the injury had been one pair or one trio living alone. The one
run of six trios together used the earlier rule and no guards. Brian,
2026-12-21, after asking which it was:

> "Every test uses the array or group of trios going forward please."

- **What it settles.** A test of cells in LivingAgent is run on a group of
  trios, not on a single pair, trio or cell alone.
- **Which trio,** in his words a moment later: *"trio = 1 static and 2
  learners."*
- **How many** he did not say in those sentences. Earlier the same day he
  asked for "half a dozen trios with 2 learners and 1 static", so six is
  what Fable builds unless he says otherwise. How the static cell and the
  learners read each other he did not say either; Fable uses the static
  cell leading, which did best alone.
- **Fable's addition, not his.** A single trio is run beside the group as a
  control, because a larger state holds more as born and that has to be
  told apart from what a group does. He has not ruled on this.
- **Cost.** A group of six trios with the error carried 8 moments back takes
  about 25 minutes a life on this machine as the probes are written.

Recorded by Fable 5.2 (terminal).

## 2026-12-22 — Brian: the cells' job is to perceive the passage of time

Brian, 2026-12-22, when asked what Luthi's cells are for and what they should be trying to get right each moment:

> "But their job is to percieve the passage of time. How much training is there really for this?"

Recorded by Fable 5.2 (terminal). What follows is Fable's, not Brian's:

- Most of the 2026-12-21 runs asked a group to give back what came in some moments ago. That was Fable's choice of exercise for measuring whether a state holds anything. It is not the cells' job. Only the "time added up" lives asked about time.
- Not yet measured: how much of the passage of time a group perceives at birth, with nothing learned, and how much learning adds.
- He has not said this is their only job. The day before he wrote: "I am seeing the potential for these cells to learn to do more things, perhaps even reason."
