# Campaign log — SS-SPRING vs SPRING vs PRIME-SR

**Handoff document.** Read this first in a new session; it is self-contained. Last
updated 2026-12-17: §5 **Phase I, I4 RESULT** and I2 RESULT (frozen-system calibration: the
controller's β rises with the probe step on N2-eq, CO and N2-4.0, so the proposed
curvature-matched probe step is dead with the present controller, §4 item 17; N2-4.0
tolerates a ~3× smaller Kaczmarz++ step than the other two). **I1 read 2026-12-17:
ĥ falls with stretch (N2-eq 13 Ha → N2-4.0 5–7.6), matched step 2–7× the probe's and
4–50× inside the edge on every cell, so the scalar energy-scale hypothesis is dead; ĥ
along the update collapses to 0.27 Ha 20 epochs before the H1 event (soft mode).** The I2 files
also show stretched N2's Gram ~8× larger than N2-eq's or CO's at 10k; **I3** (Gram
scale across the stretch scans) is written and parked; **I4** (full 100k N2-4.0 runs
with the damping tied to the Gram scale, new `relative_damping` option) **ran: 0/8
diverged, control 2/2; eval 11.76 ± 1.02 mHa against SPRING(0.99)'s 14.99 ± 4.38 (2026-12-17).** Before
that, 2026-12-06: §5 **Phase I** added (hypothesis: the probe runs at the wrong
Kaczmarz++ step because eta = eta1·eta2 and the split is set by an energy scale h;
measurement tooling written and checked locally, **nothing run on Savio yet**). Before
that, 2026-11-13: §5 **Phase G follow-up (G4/G5)**: at the same multiples of their
own equilibrium bond as the N2 scan, C2 never diverges (0/20) and CO rarely does (3/25,
only at 1.84-1.98x), while N2 fails on every seed by 1.79x. The failure is essentially
N2-specific; this corrects Phase G's "stretched heavy-atom multiple bonds". Before that,
2026-11-08: §5 **Phase H, H1 RESULT** (θ frozen at snapshots of a diverging
E14 s0 replay: Kaczmarz++ diverges on the frozen system at every β from 500 epochs
before the event, while the run's own probe does not; H1 not supported, discrepancy
open). Before that, 2026-10-29: §5 **Phase G RESULT** (the original SS-SPRING on more strongly
correlated systems: it fails on stretched N2 from ~3.2 Bohr and once on CO at 4.0, and
is clean on C2, stretched H10 and both H4 squares; §4 item 16).
The optimizer code on master is now the original E14 code again (tag
`ss-spring-original`); Phase F's flags are gone. Before that, 2026-10-12: §5 Phase F
**F6 RESULT** (the β\* guard as a method: stable but 3-8x less accurate, rejected).
Before that, 2026-10-08: §5 Phase F **F4d RESULT** (centre-first Gram fixes the float32
numerics but not the catastrophe: 6/6 fail; the probe diverges before every event while
β stays frozen at ~0.997). Before that, 2026-10-07: **F3b RESULT** (carried-momentum cap fails). Before
that, 2026-10-01: added **§5 Phase F**, the plan to stabilise SS-SPRING on stretched
N2 — recommended steps only, **nothing run yet**. Before that, 2026-09-25, after E19
settled the stretched-N2 divergence (§4 items 9-15, §5 Phase E). All runs on Savio
GTX2080TIs.

**Campaign summary report for non-specialist readers (2026-08-17):** [SS-SPRING — full
campaign summary](https://wandb.ai/ren27-university-of-california-berkeley/vmcnet-phase-c/reports/SS-SPRING-%E2%80%94-full-campaign-summary--VmlldzoxNzc1MDYwNA) — covers all three phases with **no E-numbers or internal
terminology**: what was run, what was tested, what the result was, plus the ruled-out
list and the regret framing. 12 panels spanning all three wandb projects. Built by
`slurm/report_campaign_summary.py`, which edits in place via `from_url` (a bare
`wr.Report()` + `save()` would mint a duplicate). Re-verify after any change.

> **Update (2026-11-13), G4/G5: the failure is essentially N2-specific.** Stretching C2
> and CO to the same multiples of their own equilibrium bond as the N2 scan (1.39x to
> 1.98x): C2 0/20 diverged, CO 3/25 (only at 1.84-1.98x), N2 12/18 from 1.59x and 5/5
> at 1.79x (p = 0.004 against either). SPRING(0.99) 0/24. Survivors still tie
> SPRING(0.99). See §5 "Phase G follow-up".
>
> **Update (2026-10-29), Phase G: the failure is not strong correlation.** (Its first
> wording, "specific to stretched heavy-atom multiple bonds", was too broad — corrected
> by G4/G5 above.) On 72 new runs with the original
> SS-SPRING code, SS-SPRING diverges on N2 at 3.2 Bohr (1/5) and 3.6 Bohr (5/5), and on
> CO at 4.0 Bohr (1/5). It is clean on N2 at 2.4 and 2.8, C2, the H10 chain at 1.8 and
> 3.6 Bohr, and the 1.0 Bohr H4 square. SPRING(0.99) diverges nowhere (0/27). Where
> SS-SPRING survives it ties SPRING(0.99) (all differences within ~2.3σ). See §5 Phase G.
>
> **Current state (2026-09-25): all phases complete, and the stretched-N2 divergence is
> diagnosed.**
>
> - **Claim B has one counterexample, and it is a momentum problem, not an SS-SPRING
>   defect.** On N2 at 4.0 Bohr SS-SPRING diverges on **6/8 seeds** (E14+E15), and plain
>   fixed-momentum SPRING at mu=0.995 diverges on 2/3 (E16) at the same eta and norm cap.
>   SPRING(0.99) and PRIME-SR complete 3/3. When SS-SPRING survives it is the best arm on
>   the board (12.272 mHa on 2 seeds, vs SPRING(0.99) 14.990 and PRIME-SR 17.606).
> - **Mechanism, confirmed by intervention (E19):** the realized update step is too large
>   on this geometry, and the norm constraint is a *load-bearing stabilizer* that
>   postpones divergence while it binds. Loosening or removing it made 5 of 6 seeds fail
>   ~3× sooner. E14's seeds died after the cap released as the inverse-time schedule
>   shrank the raw step.
> - **Both obvious fixes are closed.** Lower eta is stable but 2–73 mHa worse than
>   SPRING(0.99) (E17, E18); a looser cap diverges sooner (E19). **The untested options
>   are now a ranked plan, §5 Phase F (2026-10-01, nothing run).** Its first step (F1) is
>   a zero-GPU per-epoch check on a Savio login node.
> - Claims A and B on the other six systems are unchanged — see §3 and §5 Phase D.

> **Historical state (2026-08-15) — superseded by the banner above, kept for the record.
> Phase C is COMPLETE (E9, E10, E11 — 110 runs).**
>
> - **Claim B (SS-SPRING ≥ PRIME-SR) is the result.** Six systems, three learning rates,
>   **never lost**: 38σ on CO, 13σ on N2-eq, 12.5σ on carbon at eta=0.005, 3.9σ on N,
>   3.4σ on H4, ~7σ on carbon at 0.02; ties on O and carbon at eta=0.05. E10 won it on
>   PRIME-SR's *own* systems at its *own* settings. **This is the paper's headline.**
> - **Claim A (untuned == tuned SPRING) does NOT generalise.** Holds on carbon, H4, N, CO
>   and N2-eq (where SS-SPRING is ahead); **fails on oxygen** (0/5 seeds) and **carbon at
>   eta=0.05** (0/3). Scope it as a REGRET result: over all seven conditions SS-SPRING has
>   the lowest mean (0.036 mHa) and worst-case (0.178) regret of any arm and matches oracle
>   per-condition tuning to −0.009 mHa on average — that form holds; per-condition parity
>   does not.
> - **PRIME-SR breaks at small eta** (§4 item 8) — the clean failure this campaign was
>   built to find, now confirmed twice: 2.7x worse at eta=0.005 on carbon (E11) and
>   ~2.9 mHa behind on both N2 and CO at eta=0.002 (E10).
>
> **E10 is complete: 36/36 cells with eval energies.** Its eval phase was lost to an OOM
> and recovered from the 50k checkpoints; the two externally-killed cells were rerun in
> full. The ordering never changed through any of it.
>
> **PHASE D IS QUEUED, NOT RUN (added 2026-08-26).** All four paper experiments are
> being re-run at **100k epochs** -- the iteration count both the SPRING and PRIME-SR
> papers report at, and the answer to E10's non-convergence caveat below. Scripts are
> written and verified; nothing has been submitted. See §5 Phase D for what changed and
> §10 for the submit order. Phase C's numbers stand until Phase D replaces them.
>
> **Standing caveat on E10: nothing is converged at 50k** (every arm still improving
> 0.1–1.0 mHa per 5k epochs, absolute errors 9–20 mHa vs 0.2–0.8 on the atoms). It
> compares arms at a **fixed budget**, not at their asymptotes.

---

## 1. The goal

Two claims about **same-sampled SPRING (SS-SPRING)**, our adaptive-momentum variant:

- **Claim A** — untuned, it matches *optimally tuned* SPRING.
- **Claim B** — it matches or beats **PRIME-SR** (Wang & Liu, arXiv:2604.18357), the
  competing adaptive-momentum SR method.

**Status after Phase C (E9, E10, E11): the claims have separated.** Claim B holds
everywhere tested — **six systems, three learning rates, never once lost**, including on
PRIME-SR's own N2-eq and CO at PRIME-SR's own settings. **Claim A does not generalise**:
it holds on carbon, H4, N, CO and N2-eq, and fails on oxygen (0/5 seeds) and carbon at
eta=0.05 (0/3). See the table in §3 and the detail in §5.

A third result arrived unlooked-for and is arguably the most publishable: **PRIME-SR
fails badly at small learning rate** (§4 item 8) — the clean PRIME-SR breakage this
campaign was originally set up to find.

## 2. The three methods

All three are stochastic-reconfiguration optimizers for neural-network VMC that differ
*only* in how they set the momentum applied to the previous update:

| | momentum | sees the step size? | sees the energy residual? |
|---|---|---|---|
| **SPRING** | fixed `mu`, hand-tuned (paper default 0.99) | no | no |
| **PRIME-SR** | `mu_k` recomputed each step from the sampled Gram-matrix spectrum (effective dimension α, numerical rank, principal-subspace overlap) | **no** | **no** |
| **SS-SPRING** | `beta` from a *same-sampled probe*: a second SPRING solve on the same sampled operators against a fixed synthetic target, whose measured residual contraction sets the momentum | yes, via the probe | no |

Implementations: `vmcnet/updates/{spring,prime_sr,same_sampled_spring_unified}.py`.

## 3. Headline result (E7, as qualified by E9/E10/E11, then by Phase D/E)

> *** SUPERSEDED IN PART BY PHASE D/E (2026-09-13, corrected 2026-09-25). CLAIM B HAS A COUNTEREXAMPLE. ***
> Everything below is the 50k picture and its numbers still stand at 50k, but the
> protocol of record is now 100k (Phase D), and on **N2 at 4.0 Bohr — the seventh
> system, first run in E14 — SS-SPRING diverges to NaNs on 6/8 seeds (E14+E15).**
> SPRING(0.99) and PRIME-SR complete 3/3, but SPRING at mu=0.995 also diverges 2/3
> (E16), so this is a high-momentum instability on this geometry rather than a defect
> specific to SS-SPRING (§4 item 9). "Six systems, never lost" is no longer the
> sentence. Read §5 Phase D and Phase E before quoting any claim here, and state Claim B
> as "at least as good as PRIME-SR wherever it is stable, with one system where it is not
> stable at all."
>
> **Read §5 Phase C before quoting anything here.** E7's two-system tie is real but does
> **not** generalise: across eight conditions Claim B never loses, while Claim A fails on
> oxygen (0/5 seeds) and on carbon at eta=0.05 (0/3). The summary across everything
> measured:
>
> | condition | Claim A (ties best fixed mu) | Claim B (≥ PRIME-SR) |
> |---|---|---|
> | carbon, eta=0.02 (E7) | ✅ tie (−0.002 ± 0.013) | ✅ +7σ |
> | H4, eta=0.02 (E7) | ✅ tie (+0.017 ± 0.021) | ✅ +3.4σ |
> | N, eta=0.02 (E9) | ✅ tie (+0.024 ± 0.019) | ✅ +3.9σ, 5/5 seeds |
> | **O, eta=0.02 (E9)** | ❌ **+0.178 ± 0.066, 0/5 seeds** | ⚪ tie |
> | carbon, eta=0.005 (E11) | ✅ tie (+0.009 ± 0.028) | ✅ **+12.5σ** |
> | **carbon, eta=0.05 (E11)** | ❌ **+0.037 ± 0.010, 0/3 seeds** | ⚪ tie |
> | N2-eq, eta=0.002 (E10) † | ✅ **exceeded** (−0.257 ± 0.063, 3/3) | ✅ **+13.1σ** |
> | CO, eta=0.002 (E10) † | ✅ tie (−0.053 ± 0.095) | ✅ **+38.5σ** |
>
> † E10 is **not converged at 50k** — it compares arms at a fixed budget, not at their
> asymptotes — and its per-run MC error (0.14–0.33 mHa) is comparable to its Claim A
> margins though far below its Claim B gaps.
>
> **Claim B is the paper's defensible headline. Claim A must be scoped, not asserted.**

5 seeds, 50k epochs + 20k-epoch eval at 2000 walkers, eta=0.02, random init.

**Carbon** (mHa vs −37.8450 Ha, lower better):

| arm | mean | worst seed | spread |
|---|---|---|---|
| SPRING mu=0.99 | +0.147 ± 0.012 | +0.178 | 0.074 |
| SPRING mu=0.995 | +0.161 ± 0.004 | +0.176 | 0.023 |
| PRIME-SR | +0.217 ± 0.009 | +0.249 | 0.052 |
| **SS-SPRING** | **+0.148 ± 0.004** | **+0.157** | **0.019** |

**H4** (raw Ha, lower better): SS-SPRING **−2.03420**, SPRING(0.99) −2.03418,
PRIME-SR −2.03403, SPRING(0.8) −2.03379.

- **Claim A**: SS-SPRING ties the best fixed mu on both systems (carbon Δ = −0.002 ±
  0.013 mHa; H4 Δ = +0.017 ± 0.021). A *tie* — parity without tuning, not superiority.
- **Claim B**: beats PRIME-SR by **0.069 ± 0.009 mHa (~7σ)** on carbon, behind on
  every seed, and **0.172 ± 0.050 mHa (~3.4σ)** on H4.
- SS-SPRING is also the **most seed-stable** arm on both systems — which is precisely
  the property PRIME-SR advertises for itself.

## 4. Things we believed and then disproved

This is the most important section for a new session. Several plausible ideas died,
and re-proposing them wastes GPU-hours.

1. **Original hypothesis: PRIME-SR fails at small sample size** (as it did in PINNs).
   **Failed and inverted** (E3). At carbon N=100, PRIME-SR is the *best* arm and
   SS-SPRING the worst. Its mu_k does rise as N shrinks (0.953 → 0.970) but ~10× too
   little to matter; the predicted rise was 0.64 → 0.92.
2. **Both "adaptive" methods are nearly constant-momentum in this regime.** SS-SPRING's
   beta spans only 0.978–0.996 across every condition tested, PRIME-SR's 0.932–0.970.
   For SS-SPRING the cause is structural: `beta = (1−ρ)/(1+ρ)` with `ρ = 1 − r̂^(1/p)`,
   and the measured contraction sits at r̂ ≈ 0.91, which the 1/p root maps onto
   beta ≈ 0.994 for any sane `p`. To reach beta = 0.9 the probe would have to cut its
   squared residual 80% every 30 steps, sustained — it never does, because it chases a
   moving target and its residual plateaus at a noise floor.
3. **Momentum warm-up is the mechanism.** **Rejected** (E6). SS-SPRING's beta is
   exactly 0 for the first 60 steps (= 2·lb_window) then jumps to ≥0.95, which looked
   like an automatic warm-up. Removing it changes nothing (−2.03406 vs −2.03406).
4. **"It just finds a better constant."** **Rejected** (E8). SPRING pinned at
   SS-SPRING's measured converged beta (0.9944 carbon / 0.9924 H4) does *not*
   reproduce it — on H4 it repeats the same seed-0 failure that SPRING(0.99) has.
5. **E0's tuned-mu picks.** **Wrong** (E7). The single-seed 25k grid chose mu=0.8 for
   H4; at 5 seeds and 50k that is the *worst* arm, 0.410 ± 0.058 mHa behind SS-SPRING.
   Its carbon pick (0.995) is also slightly worse than the default 0.99. Short
   single-seed grids mis-rank momentum — this is now an argument *for* the method.
6. **E6's dramatic seed-0 anomaly.** An **undertraining artifact** — it vanishes by
   50k (E7). Do not read any 25k screen as a robustness result.
7. **eta is the step size.** It largely is not (E2) — **but only at 25k.** With the norm
   constraint on the realized step is `min(η‖φ‖, √C)`, and while the cap binds eta
   cancels out of the update entirely, so C (`norm_constraint`) behaves as the real
   step-size knob and energies look flat across a 40× eta range on carbon.
   **CORRECTED by E9/E11 (2026-08-11):** the cap *releases mid-run* on a 50k schedule —
   it binds on 37–97% of steps in the first half and is at **exactly 0** for the entire
   second half of every Phase C run. So over the back half of a long run eta **is** the
   operative step size, and E11 duly finds a 2.7× spread between arms at eta=0.005.
   Scope the original conclusion to short runs.

8. **PRIME-SR is robust.** **False for the learning rate** (E11) — this is the clean
   failure the campaign set out to find (§1). PRIME-SR is 2.7× worse than every other arm
   at eta=0.005, with a swing of 0.242 mHa across eta=0.005/0.02/0.05 versus 0.030–0.054
   for SPRING and SS-SPRING. Mechanism, and it is not subtle: its momentum is **blind to
   eta by construction** (median mu 0.9529 at eta=0.005 vs 0.9539 at 0.05 — 0.001 across
   a 10× change), and it settles far lower than the other arms. While the cap binds that
   is masked; in the uncapped small-eta regime the accumulated step scales as
   `eta/(1−mu)`, giving 0.106 for PRIME-SR against 1.25/1.00/0.50 for SS-SPRING and
   SPRING(0.995)/(0.99) — a ~10× smaller effective step, and it simply has not converged
   by 50k. The measured ordering follows that ratio. (The scaling is an interpretation
   consistent with the ordering, not a measurement.) The PRIME-SR paper advertises
   seed-robustness and reports **no eta study**.
   **Confirmed again by E10 (2026-08-13)** on PRIME-SR's own N2-eq and CO at its own
   eta = 0.002: it lands 2.85 and 2.91 mHa behind SS-SPRING (13.1σ, 38.5σ, every seed),
   and across the six arms there the correlation of log₁₀(eta/(1−mu)) with eval error is
   r = −0.89 on both systems.
   The arm ordering is the momentum ordering. Its momentum settles at ~0.953 — between
   the two values its own paper recommends — which is precisely the wrong place to be at
   a small learning rate.

9. **SS-SPRING is unconditionally stable.** **False** (E14, 2026-09-13; corrected by
   E15-E19, 2026-09-25). On N2 at a stretched 4.0 Bohr bond it diverges to NaNs on **6/8
   seeds** (E14 3/3 at 18.6k/17.3k/23.6k; E15 3/5 at 56.3k/67.8k/16.6k), while
   SPRING(0.99) and PRIME-SR complete 3/3. In E14 it is healthy through ~10k, tracking
   both other arms to within 0.03 Ha, then loses 4-9 Hartree. Same eta and the same 14
   electrons as N2-eq and CO, where it is the best arm. **It is not SS-SPRING-specific:**
   fixed SPRING at mu=0.995 diverges 2/3 at the same eta and cap (E16). **Mechanism,
   established by intervention in E19:** the realized update step is too large on this
   geometry, and the norm constraint (C=1e-3) is a load-bearing stabilizer. Loosening it
   to 1e-2 or removing it made 6/6 diverge, 5 of them ~3× sooner (healthy until 4.1-5.8k
   against E14's 13.2-18.8k), with beta unchanged (0.9957-0.9968) and the raw step ~1.5×
   larger (3.0-3.9e-3 against 2.0-2.2e-3). E14's seeds died after the cap released as the
   inverse-time schedule shrank the raw step. Not MCMC (acceptance flat at 0.47), not a
   seed fluke, not a 100k-only effect.

10. **Under stress, beta locks near 1 or collapses toward 0 (opposite fixes).** **Neither**
    (E14 diagnostics, 2026-09-15) — this settles the standing Phase A question. beta sits
    at 0.9955-0.9966 throughout and drifts slightly *down* (0.991-0.993) through the
    blow-up while the step norm changes 2000×. The controller is inert, not runaway:
    `min(1, r_ip)` maps r_ip values of 8, 3e6 and 1e13 all to exactly 1, so a residual
    that grew a trillion-fold is indistinguishable from one that stalled, and the `alph`
    weighting decays its gain like log n / n.

11. **The accumulated step eta/(1−beta) predicts divergence.** **Refuted** (E17, E18).
    Over the 12 SS-SPRING runs with traces at four etas, diverged runs span 0.36-0.53 and
    survivors 0.20-0.53. The two largest values in the set — E18 seed 2 (0.528, diverged)
    and E18 seed 0 (0.525, survived) — are equal to three decimals with opposite outcomes.

12. **The constrain_norm/phi mismatch causes the divergence.** (The cap rescales the
    applied update but not the momentum buffer, while the next rhs subtracts A(beta·phi)
    as though the full step had been taken.) **Refuted** (E19). It predicted that
    removing the sustained capping would stabilise the run; instead every seed diverged,
    most of them sooner. This was briefly the favoured reading after E17, and it was wrong.

13. **Lowering eta fixes it.** **Closed** (E17, E18). Stable, but every stable eta is worse
    than SPRING(0.99)'s 14.990: eta=0.0015 1/3 diverged, 17.216 ± 6.415 (n=2); 0.001 0/3,
    29.186 ± 8.206; 0.0005 0/3, 87.705 ± 18.442. The eta=0.001 runs were still descending
    at 100k — undertrained, the PRIME-SR small-eta failure reproduced on SS-SPRING.

14. **beta is flat in eta, so eta/(1−beta) scales with eta.** **Only in the cap-bound
    regime** (E17). D11/E11's carbon sweep showed beta flat to 0.0016 across 10× eta, but
    those runs were capped — and while the cap binds the trajectory is eta-invariant by
    construction, so the probe sees the same parameters at every eta. When the cap does
    not bind, beta rises as eta falls: ~0.996 (0.002) → ~0.997 (0.0015, 0.001) → ~0.998
    (0.0005). E17 was designed on the flat-beta assumption, and its predicted accumulated
    steps were wrong by up to 2×.

15. **Cap fraction is a clean threshold for divergence.** **A risk factor, not a
    threshold** (E15 added, 2026-09-23). Over epochs 0-12k the 7 diverged runs sit at
    66.5-93% capped and the 10 survivors at 0-65.5%: a perfect rank order (AUC 1.000,
    p ≈ 5e-5) but a 1-point margin (E15 s3 66.5% diverged, s4 65.5% survived), and
    window-dependent — it fails outright at 4k-10k windows and is circular past ~15k,
    where post-blow-up epochs score as capped. What is robust at every window is E18's
    within-condition contrast (matched eta, and beta 0.99714 vs 0.99716: 35%/37% capped
    survived, 80% diverged). Cap fraction is collinear with the raw step norm by
    construction, which is why E19 had to intervene rather than infer.
    **Phase G (2026-10-29) confirms this out of sample:** on 45 new SS-SPRING runs,
    AUC 0.97, but the 7 diverged sit at 58-99% and the top survivors at 60-75%, so
    "> 60% diverges" catches 6/7 with 4 false alarms in 38.
16. **Strong static correlation is what breaks SS-SPRING.** **Refuted** (Phase G,
    2026-10-29). SS-SPRING ran 0/5 diverged on each of C2 (multireference at
    equilibrium), the H10 chain stretched to 3.6 Bohr, and the H4 squares at 1.0 and
    4.0 Bohr, and tied SPRING(0.99) on all of them. What fails is **stretched N2**:
    2.4 / 2.8 / 3.2 / 3.6 / 4.0 Bohr diverge on 0/5, 0/5, 1/5, 5/5, 6/8. At the same
    multiples of their own equilibrium bond (G4/G5, 2026-11-13), C2 diverges on 0/20
    and CO on 3/25 (only at 1.84-1.98x). SPRING(0.99) diverged on none of 51 Phase G
    runs. Do not describe the failure as "strongly correlated systems", "stretched
    dimers" or "stretched heavy-atom multiple bonds" (Phase G's first wording, too
    broad).

**Still unexplained:** SS-SPRING beats SPRING(0.99) on carbon by ~0.10 mHa at ~2σ, and
it is neither the warm-up (E6) nor the converged constant (E8). What remains is beta's
*trajectory* between those endpoints. The claims do not depend on resolving this;
treat it as future work rather than a blocker.

**Also unexplained, and this one *does* matter:** *why* the realized step is so large on
stretched N2 specifically (item 9). The divergence mechanism is established; its upstream
cause is not. The natural explanation — a broken triple bond is strongly multireference,
so the Gram matrix keeps a near-degenerate cluster and the damped solve keeps returning
large steps — is inference: Gram eigenvalues are not logged. A referee will ask whether
the same failure lurks on other stretched or multireference systems. **Answered by §5
Phase G (2026-10-29): multireference alone does not do it** (C2, stretched H10 and both
H4 squares are clean, §4 item 16), and neither does stretching a dimer: at matched
stretch ratios C2 never fails and CO rarely does, while N2 fails on every seed by 1.8x
(G4/G5). So "multireference, hence a near-degenerate Gram cluster" is not enough on
its own, and whatever makes stretched N2 special is not shared by its isoelectronic
twin CO. **§5 Phase F
(2026-10-01) lists the candidate upstream causes, each with a test:** numerical
breakdown of the float32 Gram solve, heavy-tailed per-walker Jacobian rows, raw
electron–nuclear input features at a long bond, and slow inter-atom MCMC mixing.

17. **A larger probe step lowers the controller's β** (so matching the probe step to
    eta·h would cut momentum where h is large). **Refuted** (I2, 2026-12-16). On N2-eq,
    CO and N2-4.0 frozen at 10k, a fresh controller picks β 0.992 at the as-run step
    0.002, 0.996–0.997 at 0.006–0.06, and 1.0 from 0.2 up, where the probe is unstable.
    β only rises with the probe step. Do not re-propose a probe-step change as a way
    to reduce momentum without also changing the controller (§5 Phase I).

## 5. Experiment-by-experiment

Every experiment has a wandb report with a description, takeaways, and native panels.
Reports link to their parents, and parents carry forward pointers to results that
superseded them.

### Phase A — screening (109 runs, seed 0, 25k epochs, carbon + H4, ~180 GPU-h)

| # | What | Result | Report |
|---|---|---|---|
| smoke | nchains=2000 OOM check, N2/H4 timing | no OOM on 11 GB | — |
| **E0** | SPRING mu grid {0…0.999}, carbon + H4 × eta {0.02, 0.002} | carbon plateau 0.95–0.999; H4 needs eta=0.02 (beats 0.002 by ~11 mHa). **mu picks later overturned** | [E0](https://wandb.ai/ren27-university-of-california-berkeley/vmcnet-phase-a/reports/Plots-E0-variance-vs-steps--VmlldzoxNzY4OTgyMA) |
| **E2** | eta sweep × 3 optimizers × norm constraint on/off | cap makes energy flat over 40× eta; constraint-off, 10/15 diverge within ~160 epochs; survival order SS-SPRING > PRIME-SR > SPRING | [E2](https://wandb.ai/ren27-university-of-california-berkeley/vmcnet-phase-a/reports/Plots-E2-variance-vs-steps--VmlldzoxNzY4OTgzNA) |
| **E3** | nchains {100…1000} × 3 optimizers × 2 systems | hypothesis **inverted**; but SS-SPRING won H4 at N=1000 — the thread everything after pulls on | [E3](https://wandb.ai/ren27-university-of-california-berkeley/vmcnet-phase-a/reports/Plots-E3-variance-vs-steps--VmlldzoxNzY4OTkyNw) |
| **E4** | H4 stress grid, eta × nchains, constraint off | SS-SPRING worst in the small-N/large-eta corner | [E4](https://wandb.ai/ren27-university-of-california-berkeley/vmcnet-phase-a/reports/Plots-E4-variance-vs-steps--VmlldzoxNzY4OTkyOQ) |
| **E5** | SS-SPRING knob screen (7 settings) | all within ~0.5 mHa — "untuned" claim holds; lb_window moves beta exactly as the formula predicts but not far enough to matter | [E5](https://wandb.ai/ren27-university-of-california-berkeley/vmcnet-phase-a/reports/Plots-E5-variance-vs-steps--VmlldzoxNzY4OTkzMA) |

### Phase B — mechanism and the main table (70 runs, ~215 GPU-h)

| # | What | Result | Report |
|---|---|---|---|
| **E6** | 2×2 warm-up × adaptivity, 2 systems × 3 seeds | warm-up **rejected**; both SS-SPRING arms still beat both SPRING arms; H4 margin traced to one seed → reframed as robustness | [E6](https://wandb.ai/ren27-university-of-california-berkeley/vmcnet-phase-b/reports/Plots-E6-momentum-warm-up-ablation--VmlldzoxNzY5NDE3Ng) |
| **E7** | 4 arms × 2 systems × **5 seeds**, 50k + eval | **both claims supported** (§3); E0's tuning overturned | [E7](https://wandb.ai/ren27-university-of-california-berkeley/vmcnet-phase-b/reports/Plots-E7-seeded-head-to-head-main-result--VmlldzoxNzcwMTkyNw) |
| **E8** | SPRING pinned at SS-SPRING's converged beta | matched constant **does not** reproduce SS-SPRING | [E8](https://wandb.ai/ren27-university-of-california-berkeley/vmcnet-phase-b/reports/Plots-E8-matched-constant-control--VmlldzoxNzcwMTkyOA) |

### Phase C — COMPLETE: E9, E10, E11 (110 runs, ~600 GPU-h)

Closed all three referee objections to E7. Project `vmcnet-phase-c`.
Also covered, at a high level and alongside Phases A and B, in the [campaign summary](https://wandb.ai/ren27-university-of-california-berkeley/vmcnet-phase-c/reports/SS-SPRING-%E2%80%94-full-campaign-summary--VmlldzoxNzc1MDYwNA).

| # | Script | Runs | Result | Report |
|---|---|---|---|---|
| **E9** | `e9_atoms_headtohead.sbatch` | 50/50 | Claim B holds (N +3.9σ, O tie); **Claim A fails on O**, 0/5 seeds | [E9](https://wandb.ai/ren27-university-of-california-berkeley/vmcnet-phase-c/reports/Plots-%E2%80%94-E9-N-and-O-atoms-%28generality%29--VmlldzoxNzcwOTQ1OA) |
| **E11** | `e11_eta_robustness_carbon.sbatch` | 24/24 | **PRIME-SR collapses at eta=0.005** (+12.5σ); Claim A fails at eta=0.05 | [E11](https://wandb.ai/ren27-university-of-california-berkeley/vmcnet-phase-c/reports/Plots-%E2%80%94-E11-learning-rate-robustness-%28carbon%29--VmlldzoxNzcwOTQ2NA) |
| **E10** | `e10_molecules_hometurf.sbatch` | 34/36 | **Claim B's best result**: +13σ N2, +38σ CO on PRIME-SR's home turf; SS-SPRING best arm on both | [E10](https://wandb.ai/ren27-university-of-california-berkeley/vmcnet-phase-c/reports/Plots-%E2%80%94-E10-N2-eq-and-CO-%28PRIME-SR-home-turf%29--VmlldzoxNzcyNTE3Mg) |

#### E10 — N2-eq and CO, PRIME-SR's home turf (eta = 0.002)

**EVAL energies, mHa above reference** (recovered from checkpoints — see below):

| arm | mu | eta/(1−mu) | N2-eq | CO |
|---|---|---|---|---|
| SPRING mu=0.9 | 0.90 | 0.020 | 20.018 ± 0.105 | 18.270 ± 0.132 |
| SPRING mu=0.95 | 0.95 | 0.040 | 14.900 ± 0.328 | 12.872 ± 0.248 |
| PRIME-SR | ~0.953 | 0.043 | 14.260 ± 0.123 | 12.063 ± 0.160 |
| SPRING mu=0.99 | 0.99 | 0.200 | 11.818 ± 0.095 | 9.607 ± 0.024 |
| SPRING mu=0.995 | 0.995 | 0.400 | 11.668 ± 0.048 | 9.210 ± 0.025 |
| **SS-SPRING** | ~0.995 | 0.400 | **11.410 ± 0.108** | **9.157 ± 0.118** |

- **Claim B, decisively — SS-SPRING is the best arm on both systems.** Ahead of PRIME-SR
  by **2.849 ± 0.217 mHa (13.1σ)** on N2 and **2.906 ± 0.075 (38.5σ)** on CO, 3/3 seeds
  on both. Strongest Claim B result in the campaign, on the ground most favourable to
  PRIME-SR.
- **Claim A met on CO, exceeded on N2.** CO: clean tie with the best fixed mu
  (−0.053 ± 0.095, 0.6σ). N2: SS-SPRING ahead of every fixed value **on every seed**
  (−0.257 ± 0.063 vs mu=0.995, 3/3). Temper the σ: 0.257 mHa is the order of the per-run
  MC error (0.14–0.33 mHa) and the paired s.e.m. of 0.063 is smaller than independent MC
  noise on 3 pairs would predict, so **the 3-of-3 sweep is the robust statement**.
- **The added arms were what made this interpretable.** Against the paper's own grid
  (mu ≤ 0.95), SS-SPRING would have "beaten tuned SPRING" by 3.5 mHa on N2 / 3.7 on CO —
  almost pure `eta/(1−mu)` artifact. See §4 item 8.
- **E11's mechanism reproduces**: r(log₁₀ eta/(1−mu), eval error) = **−0.89 on both**.
  The arm ordering is the momentum ordering.
- **Contradicts the PRIME-SR paper**: mu = 0.99 and 0.995 ran stably on both systems for
  every completed seed. Their reported instability at 0.99 here did not reproduce.

**⚠ Standing caveat: nothing is converged at 50k.** Every arm was still improving by
0.1–1.0 mHa per 5k training epochs at the end; absolute errors are 9–20 mHa against
0.2–0.8 on the atoms. The eval phase measures the wavefunction reached at 50k — it does
not fix under-convergence. **E10 compares arms at a fixed budget, not at their
asymptotes**; PRIME-SR is still falling ~0.3 mHa/5k, so its deficit would partially close
with a longer run. Per-run MC error is 0.14–0.33 mHa (eval ran at 1000 walkers, and these
are larger systems): far below the Claim B gaps, comparable to the Claim A margins.

**THE EVAL PHASE WAS LOST AND THEN RECOVERED — the operational lesson.** The first
submission finished 50k training on 34 of 36 runs and then *every one* died entering
eval with `RESOURCE_EXHAUSTED` (~7.94 GiB). The presets set `eval.nchains=2000` against
`vmc.nchains=1000`, so eval doubles the walker count; at 14 electrons × 16 determinants
that does not fit an 11 GB GTX2080TI. Carbon (6 electrons) did fit, which is why E7/E9/E11
never hit it. Recovery cost ~40 GPU-h instead of a ~300 GPU-h redo, via
`slurm/e10_eval_recovery.sbatch`:

- reload `checkpoints/50000.npz` — **not** `best_checkpoint.npz`, the reload default,
  which vmcnet picks on best error-adjusted *running average* energy: a best-of-training
  selection landing at a different epoch per arm, which would bias the comparison;
- `--config.vmc.nepochs=0` so `range(50000, 0)` is empty and control falls straight to
  eval (the training burn is skipped automatically when reloading);
- `--config.eval.nchains=1000`. Eval energy is an unbiased mean either way — walker count
  sets the error bar, not the expectation — so this stays comparable to the atoms.
- Keep `--job-name=e10-hometurf` so the `.out` matches the parser's glob; it prefers
  whichever file per index has eval epochs and merges the training tail back in.

`e10_molecules_hometurf.sbatch` now hard-codes `eval.nchains=1000`. **The presets
`preset_configs/{N2_eq,CO}.json` still say 2000** — fix them before any new script uses
those presets, or this recurs on anything N2-sized or larger.

**Recovering eval changed no conclusions**: arm means shifted by −0.65 to +0.41 mHa and
the ordering was identical on both systems to the training tails.

**The two externally-killed cells were rerun and are complete.**
`e10_N2_eq_spring_mu0.995_s2` and `e10_CO_spring_mu0.9_s0` died near epoch 1200 on the
first pass with no NaN and no traceback; both reran cleanly to 50k + eval, and the N2 one
turned the Claim A comparison there from a 2-seed hedge into a 3-of-3 sweep. Their
superseded wandb runs are retained as `*_killed1200` with `x_experiment=E10_superseded`
so they stay visible without polluting the panels.

**E9 — N and O atoms** (mHa above reference, 5 seeds, paired deltas):

| arm | N | O |
|---|---|---|
| SPRING mu=0.95 | 0.268 ± 0.007 | 0.764 ± 0.011 |
| SPRING mu=0.99 | 0.214 ± 0.013 | **0.604 ± 0.041** |
| SPRING mu=0.995 | **0.197 ± 0.012** | 0.630 ± 0.041 |
| PRIME-SR | 0.260 ± 0.010 | 0.795 ± 0.041 |
| SS-SPRING | 0.221 ± 0.011 | 0.783 ± 0.048 |

- N: Claim A holds (vs best fixed mu +0.024 ± 0.019, 1.3σ); Claim B holds (vs PRIME-SR
  -0.039 ± 0.010, 3.9σ, **5/5 seeds**).
- O: **Claim A fails** (vs SPRING(0.99) +0.178 ± 0.066, 2.7σ, **0/5 seeds won**); Claim B
  degrades to a tie (-0.012 ± 0.073). SS-SPRING is also the *least* seed-stable arm on O
  (spread 0.276) — the reverse of E7.
- The optimal mu differs by system: 0.995 on N, 0.99 on O. **Caveat: on N the grid does
  not bracket its optimum** (monotone in mu, best at the 0.995 edge), so N's tuned
  baseline is understated and Claim A's tie there would likely narrow against mu=0.999.
  Index-compatible to add: `case 5)` + `sbatch --array=50-59` (10 runs, ~45 GPU-h).

**E11 — carbon eta robustness** (mHa, 3 seeds; eta=0.02 column is E7, same protocol):

| arm | eta=0.005 | eta=0.02 | eta=0.05 | swing |
|---|---|---|---|---|
| SPRING mu=0.995 | **0.162 ± 0.001** | 0.161 | 0.191 ± 0.001 | 0.030 |
| SS-SPRING | 0.172 ± 0.027 | 0.148 | 0.192 ± 0.010 | 0.044 |
| SPRING mu=0.99 | 0.201 ± 0.012 | 0.147 | **0.155 ± 0.004** | 0.054 |
| PRIME-SR | **0.435 ± 0.025** | 0.217 | 0.193 ± 0.004 | **0.242** |

- **The ranking does NOT survive a change of eta.** PRIME-SR is 2.7x worse than every
  other arm at eta=0.005 and its swing is 4-8x larger than anyone else's.
- Claim A holds at 0.005 (+0.009 ± 0.028) and **fails at 0.05** (+0.037 ± 0.010, 3.8σ,
  0/3 seeds). Claim B: +12.5σ win at 0.005, tie at 0.05.

**Mean regret across all seven 50k+eval conditions** (C/N/O at eta=0.02, C at 0.005 and
0.05, N2/CO at 0.002), measured as mHa behind the best arm in each condition:

| arm | mean regret | worst-case regret |
|---|---|---|
| **SS-SPRING** | **0.036** | **0.178** |
| SPRING(0.995) | 0.055 | 0.257 |
| SPRING(0.99) | 0.131 | 0.450 |
| PRIME-SR | 0.913 | 2.906 |

**SS-SPRING has the lowest mean AND worst-case regret of any arm.** Against *per-condition
oracle tuning* it gives up only **−0.009 mHa on average** (i.e. marginally ahead), worst
case +0.178 (O), best −0.257 (N2). So the defensible form of Claim A is a **regret**
statement — best untuned default, parity with oracle tuning on average — not per-condition
parity, which fails on O and on carbon at eta=0.05.

> **CORRECTION (2026-08-15).** An earlier version of this log said "leaving SPRING at its
> published 0.99 beats SS-SPRING ~4x on mean regret". That was computed over only the four
> E9/E11 conditions, excluding E7 carbon and both E10 molecules — the two conditions
> SS-SPRING wins outright. Over all seven it is wrong and the ordering reverses. Use the
> table above.

**Next: E10, reframed.** It was gated on E9 confirming generality. Claim B generalised
and Claim A did not, so run E10 as a **Claim B** test on PRIME-SR's home turf — and do
not expect the tuned-SPRING arm to lose. E10 uses **eta = 0.002**, *below* E11's smallest
value and deep in the uncapped regime where PRIME-SR was worst by 2.7x. That is now the
sharpest prediction in the campaign.

**E10's arms were changed on 2026-08-11 in light of E11 — do not revert them.** The
original grid was mu ∈ {0.9, 0.95} only (the PRIME-SR paper's values), with 0.99
excluded because they report it unstable there. E11 makes that unusable: at eta=0.002
the cap essentially never binds, and in the uncapped regime the outcome tracks
`eta/(1−mu)` — 0.020 / 0.040 for the SPRING arms and 0.043 for PRIME-SR, against
**0.400** for SS-SPRING at its converged 0.995. SS-SPRING would win on a ~10× larger
effective step, for reasons unrelated to adaptivity, and any referee reading E10 next to
E11 would catch it. Arms 4 (mu=0.99, a fair tuned baseline) and 5 (mu=0.995, the
matched-constant control, cf. E8) were added; indices 0–23 keep their meaning. If the
high-mu arms really are unstable on N2/CO while SS-SPRING at beta≈0.995 is not, that is
itself a strong result — watch the `mu` trace and `check_for_nans`.

```bash
sbatch --exclude=n0135.savio3 --array=0-2,6-8,12-14,18-20,24-26,30-32 slurm/e10_molecules_hometurf.sbatch   # N2 first, 18 runs
```

Then CO with `--array=3-5,9-11,15-17,21-23,27-29,33-35`. **Re-time before committing to
the CO half**: the ~10–14 h/run figure extrapolates from a 200-epoch smoke test, so read
the per-epoch rate out of the first `.out` within ~30 min and multiply. All 36 runs is
~360–500 GPU-h.

**Infrastructure note — one bad GPU on n0135 cost 44 of the first 74 tasks.** All failures
were on `n0135.savio3`, dying in 1-57 s in the pre-flight `jax.devices()` check with
`CUDA_ERROR_NO_DEVICE`. n0135 *also* completed six normal 4-hour runs in the same window:
it has 4 GPUs and at least one is bad. The bad GPU freed its slot every few seconds and
was backfilled repeatedly, shredding tasks while healthy GPUs each held one run for 4+
hours. `sinfo` showed it `mixed-`, REASON `none` — **SLURM does not know it is broken**.
Resubmitting with `--exclude=n0135.savio3` recovered all 44 cleanly. Diagnose any repeat
with failures clustered on one NodeList at seconds-long Elapsed:

```bash
sacct -j <jobid> --format=JobID%22,NodeList%16,State%14,ExitCode,Elapsed | grep -v batch
```

### Phase D — COMPLETE (172 runs, 169 with eval): the same four experiments at 100k

**Result (2026-09-13).** 169/172 cells carry an eval energy. The three missing are the
appended `spring_mu0.999` arm on the molecules (`d10_N2_eq_spring_mu0.999_s1/s2`,
`d10_CO_spring_mu0.999_s1`), which NaN'd at ~15k epochs — `eta/(1-mu) = 2` at
eta=0.002, exactly the instability the D10 header flagged as possible. That arm is a
baseline-strengthening extra, not a table column; the other six arms are complete on
every system and seed.

**mHa above reference, 100k + eval.** Best fixed mu per system in *italics*.

| system | SPRING 0.95 | SPRING 0.99 | SPRING 0.995 | SPRING 0.999 | PRIME-SR | SS-SPRING |
|---|---|---|---|---|---|---|
| carbon (D7) | — | 0.138 ± 0.004 | *0.127 ± 0.006* | — | 0.183 ± 0.007 | 0.142 ± 0.013 |
| N (D9) | 0.230 | 0.170 ± 0.008 | *0.157 ± 0.001* | 0.204 ± 0.032 | 0.217 ± 0.009 | **0.157 ± 0.014** |
| O (D9) | *0.405 ± 0.135* | 0.453 ± 0.029 | 0.478 ± 0.030 | 0.572 | 0.577 ± 0.025 | 0.603 ± 0.045 |
| N2-eq (D10) | 14.050 | 11.120 ± 0.092 | *10.930 ± 0.056* | (1 seed) | 13.266 ± 0.105 | **10.576 ± 0.094** |
| CO (D10) | 11.667 | 8.838 ± 0.114 | *7.917 ± 0.743* | (2 seeds) | 11.219 ± 0.153 | 8.325 ± 0.210 |
| carbon eta=0.005 (D11) | — | 0.176 | *0.145 ± 0.008* | 0.159 | 0.378 ± 0.027 | 0.149 ± 0.004 |
| carbon eta=0.05 (D11) | — | *0.127 ± 0.009* | 0.142 | 0.146 | 0.138 ± 0.006 | 0.132 ± 0.007 |

H4 (D7, raw Ha): SS-SPRING **−2.03421**, SPRING(0.99) −2.03420, PRIME-SR −2.03410,
SPRING(0.8) −2.03393.

**What changed from 50k, and what did not.**

- **Claim A survives doubling the budget, with the same exception.** SS-SPRING ties or
  beats the best fixed mu on carbon, H4, N, N2-eq and both carbon etas, and still
  **loses on oxygen** (+0.198 against mu=0.95). Carbon at eta=0.05 is now a tie
  (+0.005 ± 0.011) where it lost at 50k, so that half of the 50k caveat was an
  undertraining artifact; oxygen was not.
- **CO flipped from a tie to a narrow loss** (SS-SPRING 8.325 vs mu=0.995's 7.917),
  but mu=0.995's s.e.m. there is 0.743 across 3 seeds — the largest on the board — so
  treat this as noise, not a result, until it has more seeds.
- **E10's non-convergence caveat is retired.** The molecular absolute errors fell from
  ~11.4/9.2 mHa to 10.6/8.3, and arm ordering is unchanged. 100k is now the protocol of
  record for the whole results section.
- **PRIME-SR's small-eta failure reproduces at 100k**: 0.378 mHa at eta=0.005 against
  0.145-0.176 for everything else, a 2.4x gap. §4 item 8's mechanism holds.
- **Claim B held on all seven Phase D conditions** (O is a statistical tie:
  0.603 ± 0.045 vs 0.577 ± 0.025). It is Phase E that breaks it.

### Phase E — COMPLETE (57 runs, 54 with eval): the paper's two missing baseline columns

**Why.** The comparison table in both papers carries MinSR and MinSR+M columns, and
neither baseline had ever been run in this campaign — the only mu=0 runs anywhere were
three Phase A E0 cells at 25k, one seed, at the wrong learning rate. N2 at 4.0 Bohr had
also never been run at all, despite the preset existing since Phase A.

- **E12** `e12_baselines_atoms_100k.sbatch` — MinSR and MinSR+M on carbon/N/O, 5 seeds,
  30 runs. 30/30.
- **E13** `e13_baselines_molecules_100k.sbatch` — the same two arms on N2-eq/N2-4.0/CO,
  3 seeds, 18 runs. 18/18.
- **E14** `e14_n2_stretched_100k.sbatch` — SPRING(0.99)/PRIME-SR/SS-SPRING on N2 at 4.0
  Bohr, 3 seeds, 9 runs. **6/9.**

Both baselines come from one new optimizer, `minsr_momentum`: mu=0 is MinSR (paper
Eqs. 41-42), mu=0.9 is MinSR+M (Eqs. 43-44). A unit test pins the mu=0 solve against
`spring.get_spring_step(mu=0.0)` to 1e-6, so the MinSR column is provably SPRING's own
linear solve with the momentum switched off rather than a lookalike reimplementation.
Learning rates are the SPRING paper's per-method tuned values (MinSR 0.1 / MinSR+M 0.2
on atoms, both 0.02 on molecules) — **not** SPRING's eta, which would manufacture a win
out of eta/(1-mu); see §4 item 8.

**mHa above reference (H4 excluded; N2-4.0 SPRING/PRIME-SR/SS-SPRING from E14).**

| system | MinSR | MinSR+M | SPRING 0.99 | PRIME-SR | SS-SPRING |
|---|---|---|---|---|---|
| carbon | 0.600 ± 0.029 | 0.254 ± 0.008 | 0.138 ± 0.004 | 0.183 ± 0.007 | 0.142 ± 0.013 |
| N | 0.741 ± 0.019 | 0.563 ± 0.172 | 0.170 ± 0.008 | 0.217 ± 0.009 | 0.157 ± 0.014 |
| O | 2.325 ± 0.050 | 3.002 ± 0.639 | 0.453 ± 0.029 | 0.577 ± 0.025 | 0.603 ± 0.045 |
| N2-eq | 21.086 ± 0.358 | 15.539 ± 0.062 | 11.120 ± 0.092 | 13.266 ± 0.105 | 10.576 ± 0.094 |
| **N2 4.0** | 35.479 ± 11.259 | 18.075 ± 0.085 | 14.990 ± 4.383 | 17.606 ± 0.714 | **DIVERGED 6/8** (E14+E15) |
| CO | 19.829 ± 0.233 | 13.586 ± 0.283 | 8.838 ± 0.114 | 11.219 ± 0.153 | 8.325 ± 0.210 |

**Reproduction against the SPRING paper's Table 1** (their values as mHa above
benchmark: MinSR 0.5/0.7/2.1/15.5/22.7/16.3; SPRING 0.1/0.2/0.5/10.1/11.5/8.6):

- The **atoms reproduce closely** — our MinSR 0.600/0.741/2.325 against their
  0.5/0.7/2.1, our SPRING 0.138/0.170/0.453 against their 0.1/0.2/0.5.
- On **molecules our SPRING matches but our MinSR does not** (SPRING 11.1 vs 10.1 and
  8.8 vs 8.6; MinSR 21.1 vs 15.5 and 19.8 vs 16.3). That is the expected shape of our
  missing KFAC preliminary phase: it exists precisely to remove the chaotic early
  stage, and the arm with no momentum to carry it through suffers most. Say so in the
  table caption rather than leaving the gap unexplained.
- **The paper's ordering inverts on oxygen** — our MinSR+M (3.002) is worse than our
  MinSR (2.325). MinSR+M is also the least seed-stable arm on the atoms (s.e.m. 0.172
  on N, 0.639 on O, against MinSR's 0.019 and 0.050), again consistent with naive
  momentum being the arm most exposed to a random start.
- Transcription warning: the paper's N2-equilibrium MinSR+M cell reads **−108.5294**, a
  full Hartree above every other entry in that row and *below* the benchmark. Almost
  certainly a typo for −109.5294. Check the arXiv v2 before citing it.

#### E14 — SS-SPRING DIVERGES ON STRETCHED N2. Claim B's first counterexample.

All three `ssu_defaults` seeds ended `VMC terminated due to Nans! Aborting.`, at epochs
18572, 17342 and 23559. This is **not** a bad start and **not** infrastructure — the
noclip energy trace shows it tracking the other arms exactly and then coming apart:

| epoch | 5000 | 10000 | 15000 | 17000 |
|---|---|---|---|---|
| SPRING mu=0.99 s0 | −108.967 | −109.088 | −109.134 | −109.144 |
| PRIME-SR s0 | −108.993 | −109.011 | −109.086 | −109.140 |
| **SS-SPRING s0** | −109.015 | −109.010 | **−100.086** | −106.038 |
| **SS-SPRING s1** | −109.084 | −109.060 | **−105.657** | −107.376 |
| **SS-SPRING s2** | −108.835 | −109.011 | **−101.048** | −108.685 |

Healthy through 10k, loses 4-9 Hartree between 10k and 15k on every seed, partially
recovers, then dies. Same eta (0.002), same preset family and same 14 electrons as
N2-eq and CO, where it is the *best* arm — so this is specific to the stretched
geometry, not to molecules or to the learning rate.

**Do not resubmit `--array=6-8` expecting a number.** Same seeds and same random init
reproduce the same divergence. The honest table cell is "diverged" — though not every
seed fails: E15's five fresh seeds went 3/5, so the rate is **6/8**, and any survivor
mean is survivorship-biased and must be quoted with the fraction.

**Mechanism: resolved — see the follow-up below and §4 items 9-15.** An earlier version
of this entry said the diagnostics (`mu`, `r_hat`, `probe_r_ip`) had to be pulled from
Savio. They did not: all of them are in the wandb run history (`scan_history`, sampled
every 10 steps), which is where the analysis below came from.

#### E15-E19 — the stretched-N2 follow-up (23 runs, all N2 at 4.0 Bohr, 100k + eval)

Everything here is at eta=0.002 with C=1e-3 unless stated. mHa above −109.2021 Ha (a
spectroscopic MLR reference — prefer arm-vs-arm comparisons). Report: [Ada-SPRING
divergence on stretched N2](https://wandb.ai/ren27-university-of-california-berkeley/vmcnet-phase-e/reports/Ada-SPRING-divergence-on-stretched-N2--VmlldzoxNzk0MDIzNw).

| exp | arm | what varied | diverged | eval (survivors) |
|---|---|---|---|---|
| E15 | SS-SPRING | fresh seeds 3-7 | 3/5 | 12.272 ± 0.807 (n=2, s4/s5) |
| E16 | SPRING mu=0.995 | momentum 0.99 → 0.995 | 2/3 | 18.049 (n=1) |
| E17 | SS-SPRING | eta = 0.001 / 0.0005 | 0/3, 0/3 | 29.186 ± 8.206 / 87.705 ± 18.442 |
| E18 | SS-SPRING | eta = 0.0015 | 1/3 | 17.216 ± 6.415 (n=2) |
| E19 | SS-SPRING | C = 1e-2 / no constraint | 3/3, 3/3 | — |

- **E15 — is 3/3 a property or a fluke?** Neither cleanly: 3/5, seed-dependent. Seeds 3
  and 6 ran healthy to 37.9k and 61.1k before failing, far later than E14's. Pooled: 6/8.
- **E16 — SS-SPRING, or high momentum?** High momentum. Fixed SPRING at 0.995 diverges
  2/3 on the same seeds, eta and cap, and its one survivor is *worse* than 0.99's.
- **E17 — is the operating point wrong rather than the method?** Stable at both etas but
  far worse, and its premise failed: beta rose to compensate (§4 item 14), so the
  accumulated step moved much less than designed.
- **E18 — is any eta both stable and competitive?** No. It landed on the pre-registered
  prior (18-20 mHa) and still diverged once. The eta axis is closed. Its within-condition
  contrast is the strongest observational evidence for the cap's role (§4 item 15).
- **E19 — mismatch, or big step?** Big step (§4 items 9, 12). The discriminating run: eta
  held at 0.002 so the raw step stays large, sustained capping removed. Over the common
  pre-divergence window 1000-4000: beta unchanged (0.9957-0.9968), raw step ~1.5× larger
  than E14's, counterfactual cap fraction 100% in every run. 5/6 left health ~3× sooner.
  No death before ~4.1k, so not E2's init chaos, and the C=1e-2 control failed in the
  same window as no-cap. C=1e-2 saved no seed — the raw step does not reach it until the
  blow-up is already underway.

Worth keeping, with a correction: `probe_res_norm` rises ~100 steps before the main
blow-up in E14 s1 (steps 10450-10550) while energy, variance and step norm are all still
normal. **Corrected 2026-10-01** (zero-compute re-check of all 12 SS-SPRING failures in
wandb history, `slurm/n2_failure_anatomy.py`): the ~100-step lead holds only for E14 s0
and s1. Elsewhere the unclipped `r_ip` first exceeds 2 at most 10–20 steps ahead (5
runs), or only at the event itself (5 runs). Treat it as a detector, not an early warning.
See §5 Phase F, step F3.

### Phase F — PLANNED, NOT RUN: stabilising SS-SPRING on stretched N2 (written 2026-10-01)

**Nothing in this section has been run.** It is the recommended plan from a literature
review and a zero-compute re-read of E14-E19 (session of 2026-09-25). Results will come
from the Savio runs below. Update each step in place as it lands, as §9 asks.

**Goal.** SS-SPRING stable on N2 at 4.0 Bohr at eta=0.002, keeping its ~12 mHa
survivor accuracy. Three constraints:
1. No new per-system knob, or Claim A is lost.
2. Nothing changes on the six systems where it is already stable. A safeguard must be
   provably inactive there; check this offline on the existing histories.
3. Every arm is reported with its divergence fraction (survivor means are biased).

#### Why these steps — observations that motivate the plan (hypotheses until F1/F2 confirm them)

These were read from existing wandb history, which is sampled every 10th step. Script:
`slurm/n2_failure_anatomy.py`.

- **The failure looks two-stage.**
  - Stage 1: every diverged run except E18 s2 has a *first* catastrophe. Within ~20
    steps the energy rises ≥1 Ha (up to ~8), the unclipped variance jumps ≥20× (up to
    ~5000×), and the pre-clip step jumps by orders of magnitude.
  - Stage 2: the run partly recovers, then NaNs 0.2k–56k steps later. E14 s1: first
    event 10,590, NaN 17,340. E16 s1: 41,450 → 97,240.
  - `divergence_check.py`'s "healthy until" therefore marks the *second* event. Any fix
    has to prevent or undo the first.
- **⚠ Largely overturned by F1 (2026-10-01; see F1 below). Kept for the record.** At
  per-epoch resolution, survivors exceed the bound too (up to 2.2×), and the post-event
  10⁵–10¹²× figures were artifacts of the 10-step sampling. The original reading was:
  **after the first event the momentum buffer exceeds what SPRING can produce.**
  - In exact arithmetic ‖φ_k‖ ≤ β‖φ_{k−1}‖ + ‖ε̄_k‖/(2√λ), because 0 ≼ P_k ≺ I.
  - All 17 surviving runs stay below 0.95 of this bound (median 0.24).
  - Every *capped* diverged run exceeds it after its first event, by 30× to 10¹²×.
  - E18 s2 crosses it at ~10,630, while variance and r_ip still look normal.
  - Nothing in exact arithmetic can break this bound, so the suspect is floating-point
    error in the Gram solve. That is the hypothesis F1 and F2 test.
  - An exploratory CPU check at init (not in the repo) pointed the same way: vmcnet's
    float32 operators stop satisfying SPRING's defining equation once ‖φ‖ is ~10³–10⁵ ×
    ‖ε̄‖, while float64 does not.
- **Early warnings are short.**
  - r_ip > 2 leads the first event by ~90 steps only in E14 s0 and s1.
  - Elsewhere it leads by 10–20 steps or not at all (healthy r_ip: median 1.00,
    p99.9 2.3).
  - A pre-clip step above 3× its trailing 500-step median marks every first event,
    0–130 steps ahead (400 in one uncapped run). It fired 3 times in 1.7M survivor steps.
  - So these signals suit rewind-and-recover, not prevention.
- **Clipped local-energy outliers do not kick the update.**
  - After unclipped-variance spikes (>10× trailing median), the pre-clip step stays at
    0.94–1.01 of its trailing median for 600 steps, in every arm.
  - E_L clipping works. The per-walker Jacobian O(x) = ∂log|ψ| is the channel nobody
    clips.
- **Initialization is not sufficient on its own.**
  - For seeds 0-2 every arm starts from identical parameters: model init is the first
    key split in `_setup_vmc`, before the optimizer exists.
  - SPRING(0.99) and PRIME-SR survive from the same inits SS-SPRING dies from.
- **The literature says the probe picks an unsafe β by construction.**
  - It targets a noise-free, consistent system (b = Ax*), so it measures the mean
    contraction that momentum accelerates.
  - Heavy-ball sketch-and-project theory guarantees acceleration only for the *mean*
    error. Second moments and noise floors grow as β→1 (Loizou & Richtárik 2020;
    Bollapragada, Chen & Ward 2024). For noisy least squares, heavy ball gives no
    acceleration at all (Kidambi et al. 2018).
  - The map β=(1−ρ)/(1+ρ) is the quadratic-optimal one with no robustness margin
    (Lessard, Recht & Packard 2016).
- **The norm cap's C=1e-3 came from a different norm.**
  - FermiNet/K-FAC's C=1e-3 bounds an *F-weighted* (Fisher) norm; see kfac_jax
    `_maybe_apply_norm_constraint`. SPRING's cap is Euclidean, by the SPRING paper's
    choice.
  - A Fisher cap on the same batch cannot see the carried momentum: SPRING makes
    Oφ_k ≈ ε̄ on its own walkers. Any function-space cap must be measured on held-out
    walkers.

#### Steps, in order

**F1 — Per-epoch confirmation on Savio.** Zero GPU, ~10 min on a login node.

```
python slurm/n2_failure_anatomy.py --logdirs "/global/scratch/users/$USER/vmcnet_logs/phase_e/e1[4-9]*/*N2_4.0*"
```

The per-epoch `.txt` files make the bound exact per step; the wandb version above had to
chain it over 10-step gaps. Read three things:
- **(a) Does any survivor exceed 1?** If so, the bound check is miscalibrated: stop and
  fix it.
- **(b) In E18 s2, E14 s0 and the rest, does the ratio cross 1 before the variance and
  energy rise, or only after?**
  - Before: numerics can *trigger* the first event, and F2's guard may prevent it.
  - Only after: numerics is stage 2 only. F2 rescues runs, but stage 1 needs F4–F5.
- **(c) Checkpoints for F2:** confirm `checkpoints/10000.npz` exists in the E14 s1 and
  E18 s2 logdirs. Both scripts used `checkpoint_every=10000`.

**F1 RESULT (run 2026-10-01 on Savio, per-epoch logdirs, 32 runs). Check (a) FAILED: the
bound as a clean signal is dead.**
- **Survivors exceed the bound.** 10 of 17 survivors exceed it at some step: max 2.22
  (E17 eta=1e-3 s0), median of per-run maxima 1.02. They include SPRING(0.99) s1/s2
  (1.15, 1.01) and PRIME-SR is close (0.98). So "ratio > 1" is routine.
  - Either float32 error is a small, constant presence in every arm, or the bound check
    misses something. Unresolved.
  - **A guard that fires at ratio > 1 would change stable runs.** It violates
    constraint 2; do not build F2's guard as written.
- **The 10-step wandb figures were artifacts.** Post-event excesses were reported as
  10⁵–10¹²×; per epoch they are **3.7–322×**. Variance swings between logged rows made
  the 10-step chained bound far too tight after an event. Retract "stage 2 is
  numerical runaway" as stated.
- **What survives is magnitude.** Before their first event, several diverged runs reach
  far above anything a survivor shows:
  - E14 s0 59.8, s2 24.3; E15 s6 85.1, s7 7.1; E16 s2 14.2; E19 C=1e-2 s0 17.4.
  - Others do not: E14 s1 5.3, E15 s3 3.95, E16 s1 2.68, E19 C=1e-2 s1 1.04, no-cap
    s0/s1 ~1.85.
  - Whether a threshold around 3–10 fires early enough to matter is the open question.
    The script now prints the first step above 1/2/3/5/10, with step counts.
- **Unchanged, because they never used the bound:** the event timings; the trigger "pre-clip step >
  3× trailing median" (3 alarms in 1.70M survivor steps; fires 0–130 steps before every
  first event); the r_ip leads; the local-energy-spike null.
- **Checkpoints confirmed:** `10000.npz` exists for both E14 s1 and E18 s2.

**F1b RESULT (run 2026-10-01, same logdirs). The bound is a clean *detector* at T=3 but
not a *precursor*.**
- **Survivors:** no survivor ever exceeds 3. Only one exceeds 2: E17 eta=1e-3 s0, for one
  step.
- **Diverged runs that cross 3 (9 of 15):** E14 s0/s1/s2, E15 s3/s6/s7, E16 s2, E19 C=1e-2
  s0/s2. All cross only **2–11 steps before the first event**. Event steps come from
  10-step rows, so in practice the crossing is the event onset.
- **Diverged runs that never cross 3:** E16 s1 (max 2.68), E19 C=1e-2 s1, and all three
  no-cap runs.
- **E16 s2 is the one early excursion** — a single step above 2 at 15,438, 23k steps
  before its event.
- **E18 s2 fails slowly.** It has no sharp event; it sits above 1 for **1,673 steps** from
  step 7,366 onward. For comparison, the most any survivor spends above 1 is 24 steps (E15
  s5), and E14 s0 spends 81. Bound violations are therefore a precursor only for this
  slow-failure mode, on one run.
- **Reading.**
  - The float32 solve breaks down *at* the catastrophe (5–85× the bound), on top of a
    low-level excess that is always present (≤2.2× in healthy runs).
  - This resolution cannot say whether the breakdown starts the catastrophe or amplifies
    it. Both happen within ~10 steps.
  - The pre-clip trigger is equally clean and equally late, so the bound adds no warning
    time.
- **Plan change.**
  - **F2 becomes logging only.** Keep the equation residual, Gram λ_max and min eigenvalue
    before clipping, the per-walker ‖O_i‖ tail, ‖Ō‖²/tr(T), and electrons per atom.
    Together they show what spikes first inside the ~10-step onset.
  - **The safeguard is F3** (skip, then rewind and reset). Trigger: pre-clip step > 3×
    trailing median, OR bound ratio > 3. Both are clean on all 17 survivors.
  - **Prevention needs F4/F5,** not an early-warning brake.
  - **First GPU experiment:** replay E14 s1 and E18 s2 from `checkpoints/10000.npz` to
    ~16k with the F2 logging. Run once with F3 off, to get per-step anatomy of the onset,
    and once with F3 on, to see whether the run recovers instead of reaching NaN.

**F2/F3 IMPLEMENTED (2026-10-01), NOT YET RUN.**
- **Code:** `same_sampled_spring_unified.py` gains two config flags, both off by default.
  The default path is unchanged, and all 57 `tests/units/updates` tests pass, 4 of them
  new.
  - **`diagnostics`** logs `diag_*` every epoch: the bound ratio, the equation residual
    (one extra jvp), carried-momentum/‖ε̄‖, Gram λ_max/trace/min eigenvalue before
    clipping/count below the damping, walker row-norm max/median, and
    ‖Ō‖²/tr(T).
  - **`safeguard`** implements F3 with the calibrated triggers (pre-clip step > 3×
    trailing 500-step median, or bound ratio > 3, or non-finite; from step 1000).
    - A first trigger skips the step.
    - A second trigger within 100 steps rewinds parameters and the probe to the older of
      two snapshots taken every 250 steps, zeroes the momentum, and caps β at 0.99 for
      2000 steps. Walkers are not rewound.
    - It logs `sg_*`. Every threshold is in `default_config.py` as a
      `safeguard_*` key.
  - The guard state attaches to the optimizer state on the first step, so it works
    from checkpoints written without it.
  - A CPU smoke test passed: a reload with `use_config_file=False` and the safeguard on
    reproduced the original energies exactly while the guard never fired.
- **Run:** `slurm/f2_n2_replay.sbatch` (array 0-3) replays E14 s1 and E18 s2 from
  `checkpoints/10000.npz` to 20k, safeguard off and on, with diagnostics on in all four.
  The original launch flags are rebuilt (preset + CLI), because a reloaded config.json
  is locked and cannot take the new keys. About 6–8 GPU-h at most.
- **Readout:** `python slurm/f2_replay_summary.py`. It prints, per arm:
  - a reproduction check against the original;
  - the outcome;
  - trigger and rewind rows;
  - for safeguard-off arms, every logged quantity over the 30 epochs before the
    catastrophe.

  Row numbers equal epochs to within one, because `reload.append` re-logs the
  checkpoint epoch.

**F2/F3 RESULT (replays run on Savio, read 2026-10-04).**

| replay | outcome | safeguard |
|---|---|---|
| E14 s1, off | catastrophe 10,470, dead at 18,513 | — |
| E14 s1, on | **reached 20,000, mean E −109.171** (pre-replay −109.098) | 1 skip (12,270), 0 rewinds |
| E18 s2, off | catastrophic by ~13,000, dead at 15,421 | — |
| E18 s2, on | **reached 20,000, mean E −109.043** (pre-replay −108.981) | 6 triggers, 2 rewinds (18,389; 19,749) |

- **Caveat 1 — no replay reproduced its original.** Max |ΔE| over the first 500 rows is
  0.14–6.6 Ha. The added ops changed float32 rounding, so each arm is a *new
  trajectory* from the same 10k state. Off-vs-on is therefore not a paired comparison.
- **Caveat 2 — E14 s1-on never met a catastrophe.** Its safeguard fired once, at 12,270,
  well after the off arm's event at 10,470. Its survival cannot be credited to the
  safeguard.
- **E18 s2-on is the real evidence that F3 works:** two rewinds, and it recovers each
  time. That is still n=1. The late, repeated triggers mean the hazard persists and
  the safeguard keeps handling it.
- **E14 s1-off onset anatomy, rows 10,450–10,472** (the mechanistic result):
  - ‖A(βφ)‖/‖ε̄‖ is already **36** and the equation residual **41** at 10,450, while
    energy, variance and step are normal.
  - Both grow steadily: carried 62 and residual 77 at 10,460; 108 and 160 at 10,466;
    286 and 677 at 10,470.
  - r_ip climbs slowly over the same window, 1.25 → 2.7.
  - The variance first moves at 10,461. Gram λ_max first moves at ~10,465. Energy and the
    step explode at 10,471–72.
  - The bound ratio stays ≤0.7 until 10,471, so the exact bound is confirmed as a
    lagging detector.
  - **Min Gram eigenvalue before clipping ≈ −0.004 throughout.** The float32 noise floor
    of the Gram solve is ~4× the damping λ=1e-3, so components below the floor are
    inverted at up to 1/λ.
  - A residual comparable to the carried momentum is what that predicts: the solve
    cannot cancel a carried component that is 36× the target.
- **Open: are carried ≈36 and residual ≈41 abnormal, or the healthy baseline?** The
  table covered only 30 rows. Run `python slurm/f2_replay_summary.py --precursors`. It
  prints 500-row bin medians from 10,000 to the event, and the safeguard-on arms give
  the healthy baseline.
  - **Clear rise over hundreds of steps:** there is a precursor with real lead time. The
    trigger becomes a cap on ‖A(βφ)‖/‖ε̄‖ (reset or shrink the momentum), which is
    free, held-out by construction, and dimensionless.
  - **Always ~40:** the noise-floor reading dominates. Raise the damping above the
    floor, e.g. λ_k = max(1e-3, c·|min eig|) (cf. F4c), or move the Gram solve to
    float64.

**PRECURSOR RESULT (`--precursors`, read 2026-10-04). The carried momentum is the
precursor; the float32 floor is not.**
- **Healthy baseline** (both safeguard-on arms, 10,000 rows each, 500-row bin medians):
  - ‖A(βφ)‖/‖ε̄‖ is **2.1–3.9**, drifting up slowly over training.
  - The equation residual is ≈0.85× carried throughout — it tracks the carried
    momentum and adds no information of its own.
  - The Gram min eigenvalue before clipping is **−0.005 to −0.010 in every run,
    healthy or not**, so the float32 floor sits 5–10× above the damping λ=1e-3 all the
    time. It is a constant background, not the trigger. Raising the damping above it
    remains a reasonable hygiene fix (F4c), but it is not *the* fix.
- **E14 s1-off:**
  - Carried is 1.7–2.2 in every 50-row bin from 10,000 to 10,399.
  - Then **12.9** in 10,400–10,449, **36 at 10,450**, and 286 by 10,470. The catastrophe
    follows at 10,471–480.
  - r_ip (1.24 at 10,450) and the bound ratio (≤0.7) gave no warning; the pre-clip step
    gives ≤10 steps.
  - Carried crossing ~10× its baseline is the only signal with a lead of tens of steps.
- **E18 s2-off:**
  - Already sick from the replay's start: carried median 78 over 10,000–10,499, and
    300–2×10⁴ thereafter.
  - Bound ratio 0.98–0.9999, i.e. φ saturating the bound as the momentum runs away.
  - Pre-clip step 10²–10⁸ under the cap while the energy degraded slowly, until it
    crashed at ~12,960.
  - A carried cap would have acted thousands of steps earlier.
- **Next — F3b, a carried-momentum cap.**
  - Whenever ‖A_k(βφ_{k−1})‖ > K·‖ε̄_k‖, rescale φ_{k−1} so the carried term equals
    K·‖ε̄_k‖ (soft), or zero it (hard).
  - It is free (A(βφ) is already computed for the rhs), dimensionless, measured on fresh
    walkers that φ was not fitted to, and it acts *before* the catastrophe.
  - Literature: SPAM clips spikes before they enter the moments; Adafactor clips updates
    relative to a running scale; F8 already proposed a separate budget for the carried
    part.
  - **Calibrate K first** (zero GPU): `python slurm/f2_replay_summary.py --carried`. It
    prints per-row percentiles in healthy rows and, for K ∈ {5, 10, 20, 50}, the healthy
    rows above K and the first crossing with its lead.
  - The caveat on K: healthy calibration comes from 2 replays of one system. Before
    claiming it is untuned, it must stay inactive on N2-eq/CO/atoms (new runs with
    `diagnostics=True`, or the cap on).

**K CALIBRATION (`--carried`, read 2026-10-04). K=10.** Per-row ‖A(βφ)‖/‖ε̄‖:

| replay | rows | median | p99.9 | max | rows > 10 | rows > 20 | rows > 50 |
|---|---|---|---|---|---|---|---|
| E14 s1, on (healthy) | 10,000 | 2.73 | 8.61 | 23 | 9 | 1 | 0 |
| E18 s2, on (healthy) | 10,000 | 3.04 | 11.3 | 33.5 | 15 | 2 | 0 |
| E14 s1, off (until 300 rows before its event) | 180 | 1.93 | 3.35 | 3.42 | 0 | 0 | 0 |
| E18 s2, off (until 300 rows before its event) | 2,761 | 225 | 3.7×10⁶ | 4.1×10⁶ | 2,545 | 2,090 | 1,786 |

- **Healthy excursions above 10 are isolated single rows** (0.1% of rows). In the failing
  runs the crossing is sustained.
  - E14 s1-off: a one-row spike at 10,211, a calm stretch at 1.7–2.0, then a sustained
    rise from ~10,400. It first exceeds 50 at 10,456, 24 rows before the event.
  - E18 s2-off: above 10 from row 10,154, ~2,900 rows before its catastrophe.
- **K=50 would be alarm-free but leaves only ~24 rows of lead.** A *soft* cap at K=10
  costs only a one-step momentum trim on the rare healthy spike, so K=10 is the choice.

**F3b IMPLEMENTED (2026-10-04), NOT YET RUN.**
- **Code:** new key `carried_cap` (default 0 = off) in `same_sampled_spring_unified.py`
  and `default_config.py`.
  - If ‖A(βφ)‖ > K·‖ε̄‖, the momentum is scaled so the carried term equals K·‖ε̄‖. That
    equals one step at momentum β·scale; the probe is untouched.
  - It logs `diag_carried_scale`, and `diag_carried_over_eps` is reported before the
    cap.
  - Tests: a cap that cannot bind is exact, and an active cap equals the scaled-momentum
    step. 26 SS-SPRING unit tests and 60 update tests pass; mypy is clean.
  - CPU smoke test: the cap engaged in the training loop and held the carried term at K.
- **Run:** `slurm/f3b_n2_carried_cap.sbatch` (array 0-11). Six failing states, each
  replayed for 10k steps from its last checkpoint before its first catastrophe:
  - E14 s0/s1/s2, E15 s7 and E18 s2 from 10k;
  - E15 s6 from 60k, 1.2k steps before its event.

  Two arms per state: diagnostics only, and diagnostics + `carried_cap=10`. The
  safeguard is off in both, so the cap is tested alone. About 20–24 GPU-h at most.
- **Readout:** `python slurm/f2_replay_summary.py --carried --logroot
  /global/scratch/users/$USER/vmcnet_logs/phase_f/f3b_carried_cap`. Each run's
  original is now found from its `reload_config.json`, and cap-active rows are reported.
- **Reading the result.**
  - Replays are new trajectories (F2 RESULT), so read it as a rate: x/6 baseline
    replays fail vs y/6 capped.
  - **If capped arms still fail,** check whether carried sat at the cap (the cap binds
    but is not enough) or never reached K (another channel).
  - **If it works,** the next gates are:
    - the cap must stay rare on N2-eq/CO/atoms (new short runs with diagnostics on);
    - a full-protocol arm, ≥8 fresh seeds × 100k at the E14 cell, against E14+E15's
      6/8.

**F3b RESULT (`--carried` readout, read 2026-10-07). The cap does NOT prevent the
catastrophe. It slows the approach, then the run dies through the uncapped probe.**

| state | no cap: first event / end | cap 10: first event / end | cap active (rows) | cap first active |
|---|---|---|---|---|
| E14 s0 | 12,780 / 19,073 | 12,810 / 12,871 | 5.6% | 12,659 |
| E14 s1 | 10,280 / 19,999 (E −106.8) | 10,720 / 10,741 | 38.8% | 10,421 |
| E14 s2 | 12,370 / 19,999 (E −102.6) | 13,690 / 13,711 | 6.5% | 13,408 |
| E15 s7 | 12,480 / 19,586 | 12,490 / 12,511 | 10.9% | 10,999 |
| E15 s6 (from 60k) | 60,780 / 69,999 (E −101.8) | **none / 60,061 — anomalous, see below** | 96.8% | 60,000 |
| E18 s2 (eta 0.0015) | **none / 19,999** (E −109.044) | **none / 19,999** (E −109.046) | 0.02% (2 rows) | 10,611 |

- **Rate: baseline 5/6 fail, capped 4/5 interpretable states fail.** No effect.
  - E18 s2 survived in **both** arms, and its cap fired on 2 rows only, so it earns no
    credit. It also means E18 s2's hazard from the 10k state is ~1/2 per replay (F2's
    off arm failed, this one did not). F2's "E18 s2-on is the real evidence that F3
    works" is weaker than written there.
  - Event epochs are within ±1.6k of the originals in both arms. The capped events are
    not systematically later.
- **The cap binds, sustained, and is not enough.** In every capped failure the pre-cap
  carried/eps sits at 10–250 for the last ~100 rows. Each step the solve rebuilds a
  momentum whose image on the next walkers is 1.5–25× the K·‖ε̄‖ it was trimmed to.
  K=10 still lets the carried term be 10× the target, so the rhs stays dominated by it.
- **What the cap does change: the approach becomes slow.** First crossing of K=10 to
  event: no cap 43 / 53 / 59 / 45 / 120 rows; cap 151 / 299 / 282 / 1,491 rows. And the
  event itself changes kind:
  - no cap: explosive, as before. +3–14 Ha in 2–3 rows, pre-clip ×10³–10⁵, bound ratio
    4–35, equation residual 10⁵–10⁷, carried 10⁴–10⁶.
  - cap: a drift. E rises ~2 Ha over ~30–100 rows, variance 10→200, pre-clip only ×10–50,
    bound ratio ≤2.2, residual ≤200. No float32-runaway signature.
  - Before a capped event the kernel degrades instead. Gram λ_max climbs 5×10³ → 2×10⁵,
    walker row-norm max/median goes from 30–80 to 10²–10³ (spikes to 7×10³), and
    mean-gradient/trace falls 15 → 2. A few walkers come to dominate the Gram.
  - Reading: the explosive stage-2 numerics are removable, but the **parameters still
    degrade**. The numerical runaway is a fast amplifier on top of a slower failure, not
    the whole failure.
- **Capped arms then die fast, through the probe.**
  - `probe_r_ip` explodes geometrically for hundreds of rows before each capped event:
    10¹¹–10¹⁷ at event −30, then `inf`, then `nan`. Implied probe-residual growth is
    ~1.3–1.6× per step. In the no-cap arms r_ip stays ~1.3 until the event.
  - The probe runs the same momentum recurrence with the same β and no cap, so it is the
    uncapped twin of what F3b capped.
  - `nan` r_ip comes from inf/inf once the probe residual overflows float32. It passes
    `min(1, r_ip)` as NaN, so the next trigger step (every p=30) makes r_hat and β NaN.
    All four capped failures end 21–61 rows after the event. The no-cap arms run to
    19–20k with a wrecked energy instead. This chain is inferred: β is not in the table.
- **E15 s6 cap arm is anomalous. Do not count it until it is explained.**
  - It has 63 rows and stops at 60,061 with no event.
  - Its carried/eps is >20 on its **first** row (median 69 over the run). Its no-cap
    sibling, from the same 60k checkpoint, never exceeds 5 before 60,638.
  - The first step's pre-cap carried should not depend on the arm, so the two arms did
    not start from the same state, or the first rows differ in a way not yet understood.
    F2 saw the same thing once: E18 s2-off carried 78 from row one, while this run's
    E18 s2 no-cap starts at ~2.
  - Read `slurm-f3b-n2-carried-cap-<jobid>_9.out` (case 4, arm 1) for the exit reason
    and the reloaded checkpoint path.
- **Still true:** carried/eps is the earliest precursor in every failing trajectory
  (healthy p99.9 3.5–11). F3b shows that trimming it alone does not stop the failure.
- **E15 s6 cap arm, EXPLAINED (2026-10-07, from its .out, its NaN checkpoint and
  per-row logs):**
  - Both arms reloaded the same `60000.npz`. On row 0 they agree on every input:
    carried/eps 3.633, β 0.9968, r_hat, probe residual 1.2e-4, ‖ε̄‖ 0.3809, walker
    stats.
  - **But their first update already differs:** ‖φ_new‖ is 45.4 (cap) vs 21.1 (no
    cap). The bound ratio is 1.65 vs 0.77, and the pre-clip step 1.7e-4 vs 3.6e-5. The
    cap was inactive on that row (scale 1), and its code path is exact at scale 1. The
    only difference is the compiled program, so this is float32 rounding.
  - That size fits the Gram noise floor. Eigenvalues below the floor (min eig ≈
    −0.005, clipped to 0) are inverted at 1/λ = 1000. The resulting contribution to
    φ is up to about ‖ε̄‖·√floor/λ ≈ 0.4·0.07/0.001 ≈ 28, the same order as the
    observed gap (24) and as φ itself.
  - Afterwards carried/eps is 41–85 from row 1, and the cap holds it at 10 (scale
    0.12–0.24). The probe residual grows ~8× per step from row 3 and overflows by
    ~row 30. r_hat and β become NaN at the 60,060 β update, and the parameters become
    NaN at 60,062.
  - The NaN checkpoint confirms it: params and φ are finite, while z_probe, φ_probe,
    32/60 residual-buffer entries, r_hat and β are NaN. **This is the first direct
    confirmation of the probe → β NaN chain.**
  - **Count it as a probe death, not a cap failure.**
- **This reopens the noise-floor reading.** The PRECURSOR RESULT called the float32
  floor "background, not the trigger". But one step from an identical state can double
  ‖φ‖ on rounding alone. That would explain why replays never reproduce (F2) and why
  the hazard is stochastic per replay. It would also explain carried/eps: the
  sub-floor part of φ is fitted to the old walkers' noise eigenvectors and would not
  carry over to fresh walkers. **Not yet verified.** The test is a one-step check from
  `60000.npz`: split φ_new into sub-floor and above-floor eigendirections, and redo
  the solve in float64.
- **One-step check written (2026-10-07): `slurm/f4_one_step_check.py`.** It needs no
  training. It rebuilds the model from the original run's `config.json`, loads the
  checkpoint and prints:
  1. the module step, cap off vs the cap path at scale 1;
  2. the split φ_new = βφ + φ_sub + φ_hi at floor = |min eig|;
  3. walker permutations, which are identical in exact arithmetic;
  4. a float64 eigh of the float32 Gram;
  5. a solve on half the walkers applied to the other half;
  6. a full float64 run, compared via `--compare`.

  The hypothesis predicts:
  - ‖φ_sub‖ is O(20);
  - only φ_sub moves under permutation;
  - φ_sub does not carry over to held-out walkers, while φ_hi does;
  - float64 removes φ_sub.

  Run it on a GPU node, ~10 min. Only the toy plumbing has been tested locally, on a
  CPU quicktest checkpoint.
- **ONE-STEP RESULT, E15 s6 `60000.npz`, float32 (run 2026-10-07). The float64 run
  ran out of memory on the 2080 Ti (local energies alone need 9 GB).**
  - **[1] The 21-vs-45 split did not reproduce.** Cap off and the inactive cap path
    give the same ‖φ_new‖ = 20.78 on this node. The doubling in the F3b replay is still
    unexplained. Candidates: GPU or node nondeterminism, or a walker set where the
    solve is more sensitive.
  - **[2] Spectrum:**
    - max 4147, min −0.0056;
    - 278 eigenvalues are negative, 358 below the damping, and **562 of 1000 below the
      floor**;
    - the new part of each step is ‖φ_sub‖ 8.1 vs ‖φ_hi‖ 4.0, on top of ‖βφ_old‖ 21.5;
    - the estimate ‖ε‖√floor/λ = 30 is an upper bound; the measured value is 8.
  - **[3] Walker permutations,** which change nothing in exact arithmetic:
    - ‖Δφ_new‖ is 2.7–3.1, about a third of each step's new part;
    - φ_sub moves by ~40% of its norm, φ_hi by ~25%;
    - so the sub-floor part is the most sensitive, but not the only one.
  - **[4] A float64 eigh of the float32 Gram leaves min eig at −0.0056** (263 negative).
    The error is in the float32 Gram matrix itself, not the eigensolve.
  - **[5] Held-out half:**
    - φ_sub transfers worse than φ_hi (ratio 1.84 vs 1.21);
    - ‖A_fit φ_sub‖ = 5.1 is already several times the target on its own walkers, so
      the solve is numerically wrong in those directions;
    - next-step carried/eps on fully fresh walkers is 22.7.
  - **Reading:** the float32 Gram's error floor is ~5.6× the damping. More than half of
    the spectrum and about two-thirds of each step's new part come from inside that
    floor. Healthy runs' equation residual of ~2–3×‖ε‖ is presumably this error, not
    "tracking carried".
  - **Prime suspect: centring after the product.** The uncentered kernel is ~15–20×
    the centred part (`diag_mean_jac_sq_over_trace`), so the subtraction cancels
    float32 digits.
  - **Section [4b] added** (replaces the float64 run). It rebuilds the Gram from
    explicit float32 gradient rows three ways: centred after, centred first, and
    float64. For each it prints min eig, the step, and the equation residual. On the
    toy it matches the module kernel to 1e-5.
  - Decides the fix:
    - **centre-first fixes it:** a cheap float32 fix to the Gram construction;
    - **only float64 fixes it:** float64 accumulation, or damping above the floor
      (F4c);
    - **neither changes the step:** the floor is not the problem.
- **[4b] RESULT (2026-10-07): CENTRING AFTER THE PRODUCT IS THE CAUSE, AND CENTRING
  FIRST FIXES IT IN FLOAT32.**

  | Gram | min eig | # < 0 | # < damping | ‖Δstep vs f64‖ | eq. residual |
  |---|---|---|---|---|---|
  | module kernel (nt, f32, centre after) | −0.0057 | 263 | 323 | **4.60** | 1.81 |
  | rows f32, centre after | −0.049 | 236 | 343 | 2.96 | 3.69 |
  | **rows f32, centre first** | 9.4e-6 | 0 | 462 | **0.066** | 0.65 |
  | rows f64 (reference) | 2.0e-5 | 0 | 462 | 0 | 0.63 |

  - ‖step‖ of the f64 reference is 5.98. **The module's step is off by 4.6, i.e.
    ~77% of the new part of every step is float32 cancellation error.**
  - Centre-first float32 agrees with float64 to ~1%. Its spectrum is correct: no
    negative eigenvalues, and 462 genuine eigenvalues below the damping.
  - The residual floor of ~0.63, even for f64, is the float32 jvp/vjp used to
    *evaluate* the residual. Read ‖Δstep‖ as the clean measure.
  - **All four SR optimizers build T this way** (`spring.py`, `prime_sr.py`,
    `minsr_momentum.py` and SS-SPRING, inherited from upstream SPRING). Every arm of
    the campaign carries this error.
  - Momentum carries each step's error for ~1/(1−β) steps: ~300 at β ≈ 0.997, 100 at
    0.99, ~20 at PRIME-SR's 0.95. That would explain why stability on N2-4.0 is
    monotone in momentum for fixed and adaptive alike (E16) — **a hypothesis, not yet
    tested.**
  - **Open:** why stretched N2? Presumably a large mean gradient relative to the centred
    part (`diag_mean_jac_sq_over_trace` 15–20) means heavy cancellation. Check with this
    script on an N2-eq / CO / carbon checkpoint.
  - The 21-vs-45 F3b split still did not reproduce (20.73 both arms on this node).
- **F4d IMPLEMENTED (2026-10-07), NOT YET RUN on N2.**
  - `vmcnet/updates/sr_kernel.py: get_sr_kernel_fn(log_psi_apply, center_first)`. It
    has the neural-tangents kernel signature, so each optimizer only changes how its
    kernel is built.
  - With `center_first` it computes the walker-mean gradient m (one vjp). It then
    takes the NTK of log ψ − ⟨stop_gradient(m), θ⟩, so the rows are J_i − m before
    the contraction.
  - Config key `gram_center_first` (default False) in all four SR blocks: `spring`,
    `minsr_momentum`, `prime_sr`, `same_sampled_spring_unified`.
  - SS-SPRING's `diag_mean_jac_sq_over_trace` is now ‖mean O‖²/tr(centred) from one
    vjp, not trace(uncentered) − trace(centred). The two are equal in exact
    arithmetic; the old formula would read ~0 under F4d.
  - **Tests:** `tests/units/updates/test_sr_kernel.py`, 7 tests. With a dominant mean
    gradient (rows x + 100), centre-first matches the float64 centred kernel to
    < 1e-5, and centre-after is >100× worse. The flag leaves each optimizer's step
    unchanged on a well-conditioned toy. The SS-SPRING statistic matches its
    definition.
  - 133 unit tests pass, mypy clean. CPU smoke runs train all four optimizers with the
    flag on through the pmap loop.
  - `f4_one_step_check.py`: [1] adds the module step with `gram_center_first`; [4b]
    adds the "F4d kernel" variant. Both should match "rows f64" on the N2 checkpoint.
  - **Run:** `slurm/f4d_n2_center_first.sbatch`, array 0-5, the same six failing states
    from their checkpoints. One arm each: F4d on, no cap, no safeguard. ~12–14 GPU-h.
    The baseline is the F3b no-cap arms (5/6 failed). Readout: `f2_replay_summary.py
    --carried --logroot .../phase_f/f4d_center_first`.
  - **F3c is on hold** pending this result.
- **F4d ONE-STEP CHECK on N2 (E15 s6 60000, GPU, 2026-10-08):**

  | Gram | min eig | # < 0 | ‖Δstep vs f64‖ (‖step‖ 5.98) |
  |---|---|---|---|
  | module kernel (old) | −0.0056 | 263 | 4.95 |
  | **F4d kernel** | −0.00054 | 121 | **0.65** |
  | rows f32, centre first (host) | 9.4e-6 | 0 | 0.066 |

  - **F4d cuts the step error 7.6×**, from ~83% to ~11% of the step, but not the 75×
    the explicit centre-first rows reach.
  - The module step with F4d gives ‖φ_new‖ 20.42 vs 20.32 (f64), and min eig
    −0.00044. The old code gives 20.76.
  - **This is not the cancellation coming back.** On a CPU toy with mean/centred =
    1538, the F4d kernel equals explicit centre-first to 1e-7, while centre-after is
    2.6e-4. Turning off nt's `_j_rules`/`_s_rules` changes nothing.
  - The leftover floor of −5e-4 ≈ float32 eps × λ_max (1.2e-7 × 4147). That points to
    the GPU's float32 contraction itself, whereas host numpy sgemm on the same rows
    gives no negatives. **Unverified.** The test would be the same centred rows
    contracted on the GPU.
  - The leftover floor is now below the damping (5.4e-4 < 1e-3).
  - **The compile sensitivity reproduced on the same node:** the inactive cap path gave
    ‖φ_new‖ 21.05 and min eig −0.0084, vs 20.76 and −0.0056 with the cap off. This
    is how the F3b arms split at row 0.
  - **Decision: run the F4d replay as is.** Whether an 11% per-step error is small
    enough is the empirical question. If F4d still fails, the next lever is the
    contraction precision: float64 or compensated accumulation of the centred Gram.

**F4d RESULT (`--carried` readout, read 2026-10-08). Centring first does NOT prevent the
catastrophe: 6/6 fail, vs 5/6 for the F3b no-cap baseline. It does fix the numerics, so
the cause is dynamical: a momentum instability that the probe sees and the β controller
cannot act on.**

| state | F3b no cap: first event | F4d: first event | F4d healthy carried/eps median / p99.9 / max |
|---|---|---|---|
| E14 s0 | 12,780 | 11,150 | 0.99 / 3.42 / 4.3 |
| E14 s1 | 10,280 | 10,350 | 2.39 / 4.49 / 4.49 (only 50 healthy rows) |
| E14 s2 | 12,370 | 12,810 | 1.04 / 2.75 / 3.33 |
| E15 s6 (from 60k) | 60,780 | 60,080 | — (no healthy window) |
| E15 s7 | 12,480 | 11,460 | 1.10 / 3.19 / 4.2 |
| E18 s2 (eta 0.0015) | none | 16,360 | 1.05 / 3.15 / 16.4 |

- **No benefit.** Event epochs land within ±1.6k of the baseline, earlier in 3/5.
  E18 s2 now stands at 2 failures in 4 replays (F2 off fail, F3b both arms survive,
  F4d fail), so its hazard from the 10k state is about 1/2.
- **F4d did fix the numerics.**
  - The Gram min eig sits at −2e-4 to −1e-3 through every approach, below the damping
    (1e-3). Before F4d it was −0.005 to −0.010. It only blows up at the event row.
  - The healthy carried/eps tail collapsed: median ~1.0 and p99.9 2.8–3.4. The K=10
    calibration (2026-10-04) had median 2.1–3.9, p99.9 8.6–11.3 and max 23–33.5. The
    old excess was the sub-floor part of φ, fitted to noise eigenvectors, and it does
    not carry over to fresh walkers. That fits the one-step check.
  - **The bound ratio stays at 0.47–0.75 on every approach row** until the event row,
    in all six runs. The step obeys SPRING's exact-arithmetic bound while carried/eps
    climbs from ~15 to ~300. The approach is not float32 runaway.
- **The approach is unchanged in shape.** carried/eps crosses K=10 35–67 rows before
  the event and K=50 9–26 rows before. Equation residual tracks it at 1.0–1.4×. Then
  there is the usual 2–3 row explosion: pre-clip ×10⁴–10⁶, λ_max ×50–500, bound ratio
  4–35. λ_max, walker row-norm ratio and mean-grad/trace stay flat until 1–2 rows
  before the event. There is no slow kernel degradation like in the capped arms.
- **New: the probe diverges before every event.** In F3b's no-cap arms r_ip stayed
  ~1.3 until the event. Under F4d it climbs over the last ~30 rows in all six: s0
  1.3→38, s1 1.5→930, s2 1.8→530, s6 1.2→730, s7 1.0→53, E18 s2 2.2→12.6.
  - r_ip is a ratio of squared-residual sums over adjacent p=30 windows, so r_ip ≈ g⁶⁰
    for per-step growth g. r_ip 10–1000 means the probe residual grows 4–12% per step.
  - The probe is a synthetic SPRING solve with a fixed target on the same A_k and the
    same β. So **the momentum recurrence itself is expanding on this A_k sequence**,
    whatever E_L does. That fits E16 (fixed SPRING at μ=0.995 fails 2/3, at 0.99 3/3
    survive).
- **The β controller cannot respond, and it leans the wrong way.**
  - r_ip enters r_hat as min(1, r_ip). With r_hat → 1, ρ → 0 and β → 1. So a growing
    probe pushes β *up*. μ visibly creeps during the approach: s0 0.9963→0.9964,
    s1 0.9968→0.9969, s7 0.9957→0.9958.
  - The EMA weight per trigger is 1−α ≈ 2 ln n / n, ~3% at step 11k and ~0.7% at 60k.
    β is effectively frozen at 0.9957–0.9971 for the whole late run.
- **The energy dips below physical before 5/6 events:** −109.1 → −110.1 (s1), −110.0
  (s2), −109.8 (s7), −109.6 (E18 s2), −109.4 (s0). The dissociation limit is
  −109.18 and the MLR reference −109.20. A 0.5–0.9 Ha variational violation on the
  sampled walkers means the parameters are being fitted to the walkers, the same
  reading as carried/eps. Not yet checked: whether pre-F4d onsets show the same dip.
- **Ranking of next levers after this result:**
  1. **β ceiling replay (decisive, cheap).** The same six states, F4d on, β capped at
     0.99 for the whole replay. This needs a small new key, since `safeguard_beta_cap`
     only acts during a post-rewind hold. If the events vanish, momentum is confirmed
     as the mechanism. The cost in energy is the question, since survivors' 12.3 mHa
     may depend on β ~0.997.
  2. **A stability channel in the controller.** Let raw r_ip > 1, sustained over a
     window, cut β (or reset φ) instead of being clipped to 1. The probe gives 10–30
     rows of warning at r_ip > 2. This keeps adaptive β where it is stable.
  3. **F3c rewind on sustained carried/eps.** It is now better calibrated: under F4d
     the healthy max is ≤ 4.5 in 5/6 states (E18 s2 has one row at 16.4), and K=10
     gives 35–67 rows of lead. Run it with F4d on and recalibrate W/M on this logroot.
  4. **Float64 contraction: deprioritised.** The approach happens inside the exact
     bound and with the Gram floor below the damping, so the remaining ~11% step
     error is not what grows.
- **Route chosen (2026-10-08): a noise-aware β target (F4a), not a fixed `beta_max`.**
  Turning on `adaptive_eta` + `adaptive_probe` (faithful Kaczmarz++) is already known to
  drive β to 1 too aggressively. The probe's system is noise-free and consistent, so the
  Kaczmarz++ rule prescribes β → 1 there. Today's β ≈ 0.997 is held only by an
  accidental negative feedback: `probe_lr` is fixed at the learning rate, and
  1 − β ≈ 2–4× `probe_lr` (§4 item 14).
- **Step 0 tooling (2026-10-08, not yet run on Savio):**
  - `f2_replay_summary.py --rip`: r_ip distribution in healthy rows, plus healthy
    firings and lead for each rule "r_ip > T on ≥ M of the last W rows". Run it on
    this logroot.
  - `slurm/rip_alarm_scan.py --logdirs "<glob>"`: the same rules over every original
    SS-SPRING run, one line per run and a per-group total. Firings on a group that
    never fails are false alarms. It also prints the median β per run.
  - Caveat: the originals predate F4d.
  - Both were tested on synthetic logdirs only.
- **Step 0 RESULT (read 2026-10-08). An r_ip alarm is dead; the probe expands routinely
  on stable systems.**
  - **F4d replays (N2):** r_ip > 2 fires 12–26 rows before the event (E18 s2: 138), with
    no healthy firings. Healthy r_ip p99.9 is 1.16–1.68.
  - **Original runs on the stable systems:** the same rule fires all the time.

    | system | r_ip > 2 firings | r_ip > 5 firings | healthy rows |
    |---|---|---|---|
    | H4 | 1,843 | 158 | 495k |
    | N / O | 222 / 214 | 14 / 18 | 740k each |
    | carbon (η 0.02) | 106 | 9 | 495k |
    | CO / N2-eq | 18 / 16 | 0 / 0 | 444k each |

    A probe whose residual grows over a 60-step window is normal and harmless there. Any
    r_ip threshold would therefore change the method on stable systems, which breaks
    constraint 2. F4b on r_ip is dropped, and the signal has to come from the main solve.
  - **Median β by system** (after 10k steps): H4 0.991–0.992; O, N and carbon
    0.993–0.995; CO and N2-eq 0.997; N2-4.0 0.995–0.997 before events; E17 0.9975–0.998.
  - **Side finding:** the original E18 s2 has median β 0.9992 after 10k and r_ip p99.9
    304, but the event detector (E +1 Ha and variance ×20) never flags it. The detector
    misses slow failures.
  - E10's `_s?_1` directories are duplicates of the `_s?` runs.
- **F5 IMPLEMENTED (2026-10-08), NOT YET RUN: the β\* guard (`beta_star_guard`).**
  - **Rule:** the main solve uses momentum min(β, 2β\*), and 0 if β\* ≤ 0. Here β\* =
    ⟨ε̄, Aφ⟩/‖Aφ‖² is the momentum that best fits this step's target on its walkers.
  - **Why 2β\*:** it is exactly the largest β with ‖ε̄ − βAφ‖ ≤ ‖ε̄‖. Past it, the
    carried term raises the residual the solve must fit, so the old direction does harm
    on the new walkers. This is the analogue of O'Donoghue–Candès adaptive restart.
  - **Properties:** no tunable constant, one dot product per step. The probe and the β
    controller are untouched. The guard switches on the existing probe sanitizer, since
    F3b's capped arms died through probe overflow.
  - **Diagnostics** (with `diagnostics=True`, whether or not the guard is on):
    `diag_beta_star`, `diag_momentum_cos`, `diag_beta_applied`.
  - **Tests:** 6 new in `test_same_sampled_spring_unified.py`, covering an inactive
    guard on a perfect fit, equality with a plain step at 2β\*, zeroing on anti-aligned
    momentum, a no-op at φ = 0, composition with the cap, and the config wiring. All 77
    update tests pass; mypy is clean.
  - **Run:** `slurm/f5_beta_star_guard.sbatch`, array 0-11, about 16 GPU-h. The guard
    and F4d are on in every run.
    - Runs 0-5: the six failing N2 states, 10k steps each. The baseline is F4d at 6/6
      failed.
    - Runs 6-11: carbon, H4, N, O, N2-eq and CO, each from its seed-0 50k checkpoint
      for 5k steps. These measure how often the guard binds where SS-SPRING is stable.
  - **Readout:** `f2_replay_summary.py --carried --guard --pattern "f5_*" --logroot
    .../phase_f/f5_beta_star_guard`.
  - **Unknown before the run:** how often the guard binds in healthy rows. It binds
    exactly when carried/eps > 2·cos(ε̄, Aφ). Healthy F4d rows have carried/eps ≈ 1, so
    it should bind rarely if the momentum stays aligned with the target (cos > 0.5).
    In the F4d approach, carried/eps reaches 15–300, so it should bind hard there. Both
    are unverified; this run measures them.

**F5 RESULT (`--carried --guard` readout, read 2026-10-09). The β\* guard stops the
catastrophe: 6/6 N2 replays reach their end epoch with no event (F4d: 6/6 failed). But it
is not a rare brake. It binds on ~100% of rows on every system, failing and stable alike,
and cuts the applied momentum from β ≈ 0.997 to ~0.5 (N2-4.0, N2-eq, CO) or ~0.2–0.3
(H4, N, O, carbon). F5 as run is therefore a different method, it breaks constraint 2
literally, and its N2 effect cannot yet be told apart from plain low momentum.**

| N2-4.0 state | F4d: first event | F5: event | F5 E, last 500 | E, 500 rows before replay | carried/eps p99.9 / max | β applied median [p5] | β\* median | cos median |
|---|---|---|---|---|---|---|---|---|
| E14 s0 | 11,150 | none (to 19,999) | −109.0788 | −109.0227 | 2.49 / 8.7 | 0.519 [0.306] | 0.260 | 0.246 |
| E14 s1 | 10,350 | none | −109.1590 | −109.0982 | 3.40 / 16.3 | 0.472 [0.271] | 0.236 | 0.242 |
| E14 s2 | 12,810 | none | −109.0656 | −109.0061 | 2.16 / 4.8 | 0.537 [0.327] | 0.269 | 0.260 |
| E15 s6 (from 60k) | 60,080 | none (to 69,999) | −109.1824 | −109.1787 | 2.56 / 13.4 | 0.478 [0.275] | 0.239 | 0.239 |
| E15 s7 | 11,460 | none | −109.1500 | −109.0736 | 3.95 / 9.0 | 0.477 [0.271] | 0.239 | 0.242 |
| E18 s2 (η 0.0015) | 16,360 | none | −109.0329 | −108.9812 | 2.47 / 31.2 | 0.549 [0.334] | 0.274 | 0.258 |

| stable system (50k → 55k) | E, last 500 | E, 500 rows before replay | guard on | rows with momentum 0 | β applied median [p5] | cos median [p5] |
|---|---|---|---|---|---|---|
| carbon | −37.8449 | −37.8450 | 99.98% | 445 | 0.272 [0] | 0.084 [−0.021] |
| H4 | −2.0342 | −2.0342 | 100% | 695 | 0.191 [0] | 0.093 [−0.049] |
| N | −54.5889 | −54.5892 | 100% | 584 | 0.252 [0] | 0.078 [−0.028] |
| O | −75.0667 | −75.0665 | 100% | 308 | 0.273 [0] | 0.099 [−0.007] |
| N2-eq | −109.5303 | −109.5307 | 99.94% | 3 | 0.615 [0.374] | 0.275 [0.178] |
| CO | −113.3181 | −113.3152 | 100% | 2 | 0.567 [0.339] | 0.257 [0.164] |

- **Report:** [F5 β\* guard vs PRIME-SR, SPRING and SS-SPRING — all molecules](https://wandb.ai/ren27-university-of-california-berkeley/vmcnet-phase-e/reports/F5-beta*-guard-vs-PRIME-SR,-SPRING-and-SS-SPRING-—-all-molecules--VmlldzoxODA4NTEzMQ==)
  (`slurm/report_f5_guard.py`). It has the E14–E19 report's four sections, with one
  subsection per molecule. The F5 runs ran offline: sync them with `--legacy`, scoped to
  F5, then run `slurm/f5_backfill_wandb.py`. That stamps x_experiment=F5, x_system,
  x_arm=f5_guard, x_seed and x_replay_of, which the report filters on.
- **Survival is a clear effect.** 0/6 fail against 11/12 for the pooled baseline (F3b
  no-cap + F4d). Fisher exact, one-sided, p ≈ 4e-4. E15 s6 is the sharpest case: F4d
  failed 80 rows into the same 60k state, and F5 ran all 10k. E18 s2 counts less, since
  it also survived both F3b arms. Carried/eps stays tame: healthy p99.9 2.2–4.0, as in
  F4d, with isolated rows up to 31 (E18 s2). Across all six runs, a single row crosses K=20.
- **No slow failure is visible either.** Every N2 arm ends below its pre-replay level,
  and none goes below the −109.2021 reference (the F4d approach dipped 0.5–0.9 Ha below
  it). The event detector misses slow failures (Step 0 side finding), so only the
  energy tail rules this out, and the variance tail has not been read yet.
- **The N2 energies have no fair baseline yet.** "Before the replay" is 10k steps
  earlier, and every original had failed by the replay's end epoch. At 20k the arms
  sit 43–169 mHa above the reference (E15 s6 at 70k: 20 mHa). The comparison needed is
  the E15 survivors s4/s5 over the same epochs. `f2_replay_summary.py` now prints the
  same-epoch energy and variance of the original and of `--reference` runs (2026-10-09).
- **The stable systems show no harm over this window, but it is a weak test.** Tail
  energies at 54.5–55k are within 0.4 mHa of the 49.5–50k level on 5/6 systems, and
  CO is 2.9 mHa lower. Same-epoch original values not yet read. Late in training the
  learning rate has decayed and the energy is flat, while momentum matters most early.
  The norm constraint may also hide the change if it binds on most rows, since then
  the step size is C whatever β is. `update_sq_norm_preclip` against C² would show this.
- **Why it binds everywhere (a reading, not verified).** It binds iff carried/eps >
  2 cos(ε̄, Aφ). Healthy carried/eps is 0.6–1.0, but cos is only 0.08–0.28, so 2 cos is
  below carried/eps on almost every row. The pre-run expectation (cos > 0.5) was wrong.
  cos is small because ε̄ on fresh walkers is mostly Monte Carlo noise. Write ε̄ = s + n.
  Even a carried term that reproduces the systematic part s exactly has cos =
  ‖s‖/‖ε̄‖. The single-batch test ‖ε̄ − βAφ‖ ≤ ‖ε̄‖ counts n as residual that the
  momentum should remove, but averaging n out over steps is what momentum is for. So
  2β\* tracks roughly twice the signal fraction of the target, whether or not the
  momentum does harm.
  - Consistent with this, the atoms and H4 (cos 0.08–0.10) get β ≈ 0.2 and 6–14% of
    rows with zero momentum, and N2-4.0 has the same cos (0.24–0.26) as N2-eq and CO
    (0.26–0.28). β\* does not single out the failing geometry in healthy rows.
- **What F5 shows, then.** On these six states, momentum ≈ 0.5 is stable for 10k steps
  where momentum ≈ 0.997 fails 0.08–6.4k steps in (F4d). This fits E16 (fixed SPRING: μ = 0.995
  fails 2/3, 0.99 survives 3/3). It does not show that the guard's adaptivity matters.
- **Next, options (the user's call):**
  1. **Attribution control (cheapest, decisive for the story).** Replay the same six
     states with the guard off and the momentum fixed, at ~0.5 (F5's applied median) and
     at 0.99 (the old β-ceiling lever). Needs a small new key. As a control it adds no
     method hyperparameter. If 0.5 survives as F5 does, the guard is just a momentum cut.
     If 0.99 also survives, a mild cut is enough and costs less accuracy.
  2. **Accept F5 as a new method.** Then it needs from-scratch 100k runs on all seven
     systems against SS-SPRING and PRIME-SR, with divergence fractions, since momentum
     ~0.2–0.6 changes the method everywhere. The 5k late windows do not establish
     accuracy.
  3. **A noise-corrected guard** that restores constraint 2. It would bind only when the
     carried term raises the residual beyond what the noise in ε̄ explains, e.g. with a
     split-batch estimate of ‖n‖. This needs design, and it must stay free of tunable
     constants.
- **Route chosen (2026-10-09): option 2, F6.** The user chose to adopt the F5 method
  and benchmark it from scratch. The attribution control (option 1) is not run first.
  So if F6 holds up, it is still open whether the guard's adaptivity matters or only
  the lower momentum does.

**F6 IMPLEMENTED (2026-10-09), NOT YET RUN: the F5 method from scratch at 100k, on
every system.** `slurm/f6_guard_scratch_100k.sbatch`, array 0-33, one arm (`ssu_guard`).

- **Method:** SS-SPRING with `beta_star_guard=True` and `gram_center_first=True`, as in
  F5. The two are not separated. `diagnostics=True` is the exact code path F5 ran. It
  also logs the applied momentum and gives forensics if an N2 seed fails. It costs one
  extra jvp per step, so wall time is not comparable to the original cells.
- **Everything else is identical to the original cells:** preset, seed, eta, schedule,
  C = 1e-3, 100k epochs, checkpoints every 10k, eval phase. Only default-off keys were
  added to `default_config.py` since Phase D (checked with git diff), and
  `preset_configs/` is unchanged. So F6 seed s has the same initial parameters as the
  original seed-s cells.

| indices | system | seeds | eta | eval nchains / nburn / nepochs | pairs with |
|---|---|---|---|---|---|
| 0-7 | N2_4.0 | 0-7 | 0.002 | 1000 / 10000 / 20000 | E14 (s0-2) + E15 (s3-7) |
| 8-10 | N2_eq | 0-2 | 0.002 | 1000 / 10000 / 20000 | D10 |
| 11-13 | CO | 0-2 | 0.002 | 1000 / 10000 / 20000 | D10 |
| 14-18 | carbon | 0-4 | 0.02 | 2000 / 5000 / 20000 | D7 |
| 19-23 | H4 | 0-4 | 0.02 | 2000 / 5000 / 20000 | D7 |
| 24-28 | N | 0-4 | 0.02 | 2000 / 5000 / 20000 | D9 |
| 29-33 | O | 0-4 | 0.02 | 2000 / 5000 / 20000 | D9 |

- **Cost:** about 450 GPU-h with a 36 h walltime. The molecules take ~0.65 s/step
  (~18–20 h plus eval each); the atoms and H4 take ~7–8 h (D7).
- **What would confirm it (stated before the run):**
  - Stretched N2: 0–1 of 8 seeds diverge (the old SS-SPRING lost 6/8). Eval energies
    are in the range of the old survivors (12.3 mHa) and of E14's SPRING (14.99) and
    PRIME-SR (17.61).
  - Stable systems: eval energies within the seed spread of the original SS-SPRING
    cells. A systematic loss there is the price of the momentum cut. It is most likely
    early in training, where momentum matters most.
- **Harvest tooling:** F6 is registered in `parse_eval_energies.py` (method name
  "SS-SPRING+guard", project vmcnet-phase-f) and in `divergence_check.py`. Their index
  maps agree with the sbatch on all 34 cells (checked), and both were tested on
  synthetic .out files.
- **Commands:**
  - Stability: `python slurm/divergence_check.py --experiment E14 E15 F6`.
  - Eval energies: `python slurm/parse_eval_energies.py --experiment F6 D7 D9 D10 E14
    E15`, then `--experiment F6 --backfill` after a scoped `wandb sync --legacy`.

**F6 RESULT (read 2026-10-12). The F5 method is REJECTED. It never diverges (0/34, and
0/8 on stretched N2 against 6/8 for the old SS-SPRING), but it is far less accurate on
every system, so it is worse than every existing arm.**

| system | F6 eval (mHa above ref) | old SS-SPRING | PRIME-SR | SPRING μ=0.99 | F6 − SS-SPRING |
|---|---|---|---|---|---|
| carbon | 1.131 ± 0.031 | 0.142 ± 0.013 | 0.183 | 0.138 | +0.99 (8.0×) |
| N | 1.255 ± 0.061 | 0.157 ± 0.014 | 0.217 | 0.170 | +1.10 (8.0×) |
| O | 3.133 ± 0.201 | 0.603 ± 0.045 | 0.577 | 0.453 | +2.53 (5.2×) |
| H4 (raw Ha) | −2.03327 ± 0.00008 | −2.03421 | −2.03410 | −2.03420 | +0.94 mHa |
| N2-eq | 34.65 ± 1.96 | 10.58 ± 0.09 | 13.27 | 11.12 | +24.1 (3.3×) |
| CO | 36.06 ± 1.38 | 8.33 ± 0.21 | 11.22 | 8.84 | +27.7 (4.3×) |
| N2-4.0 | 291.5 ± 113.3 (worst 953.8, n=8) | 12.27 (n=2 survivors of 8) | 17.61 | 14.99 | — |

- **Report:** [F6 β\* guard from scratch vs PRIME-SR, SPRING and SS-SPRING — all molecules](https://wandb.ai/ren27-university-of-california-berkeley/vmcnet-phase-e/reports/F6-beta*-guard-from-scratch-vs-PRIME-SR,-SPRING-and-SS-SPRING-—-all-molecules--VmlldzoxODA5ODE0NQ==)
  (`slurm/report_f6_guard.py`). It has F5's four sections plus an eval-energy section,
  with one subsection per molecule. The F6 runsets fill only after a scoped
  `wandb sync --legacy` and `parse_eval_energies.py --experiment F6 --backfill`.
- **Every system loses, by many standard errors.** F6 is behind every arm, including
  SPRING at μ = 0.9 on N2-eq (17.9) and CO (16.3). On H4 it trails even the mistuned
  μ = 0.8 arm (−2.03393). F4d is on too, and the two flags are not separated. But
  centre-first is exact in exact arithmetic and more accurate in float32, so it is
  unlikely to cost accuracy. The guard's momentum cut (applied β ~0.2–0.6) is the
  obvious cause. It fits the old μ sweeps, where lower μ is worse on the molecules.
- **The molecules get worse late in training.** `divergence_check.py` best vs final
  100-epoch block (mHa above ref):
  - N2-eq: best 11–15, final 29–34.
  - CO: best 14–16, final 26–38.
  - N2-4.0: best 20–84, final 30–209.

  The best blocks are close to the old arms; the final ones match the eval. So the
  energy rises over the run without ever tripping the NaN or event detector: a slow
  failure, like the F3b capped arms.
- **On the atoms the training energy dips well below the exact energy.** The best
  block is 1.7–4.8 mHa below on carbon, 2.3–4.9 on N, and 3.2–8.3 on O. The final
  block is back above it, matching the eval. Best-of-1000-blocks selection explains
  well under 1 mHa of that. So at some point the sampled energy is biased low, which
  is the same signature as F4d's 0.5–0.9 Ha dip before the N2 events. A reading,
  unverified: with little momentum, each step fits the noise of its own walker batch,
  and the walkers then report a low energy that the wavefunction does not have.
- **Stretched N2: the eval exposes a heavy-tailed local energy that training never
  sampled (per seed, read 2026-10-12).** "Tail" is the mean of the last 12% of
  training, in mHa above −109.2021.

  | seed | eval | training tail | eval − tail | eval variance [Ha²] |
  |---|---|---|---|---|
  | s0 | 954 | 100 | +854 | 52.8 |
  | s1 | 76 | 59 | +17 | 4.4 |
  | s2 | 51 | 50 | +1 | 2.6 |
  | s3 | 541 | 142 | +399 | 26.9 |
  | s4 | 384 | 141 | +243 | 19.1 |
  | s5 | 77 | 64 | +13 | 4.5 |
  | s6 | 84 | 70 | +14 | 4.7 |
  | s7 | 164 | 82 | +82 | 9.3 |

  - The eval − tail gap tracks the eval variance almost exactly: correlation 0.999
    over 8 seeds.
  - Four seeds (s0, s3, s4, s7) have eval variance 9–53 Ha² and lose 82–854 mHa at
    eval. So the wavefunction has regions of huge local energy that the fresh,
    longer-burned eval walkers find and the training walkers did not. That is the
    "fits its own walkers" signature again, now at full scale.
  - Even the four clean seeds sit at 51–84 mHa, 3–6× SPRING (15.0) and PRIME-SR (17.6).
    Their training tails are 50–70 mHa, so the training itself never got close.
  - Healthy scale: the old SS-SPRING survivors E15 s4/s5 have eval variance
    0.26 / 0.19 Ha² (wandb `x_eval_variance`). So F6 is 10–200× above healthy on every
    stretched-N2 seed, and the D10 CO SS-SPRING cells sit at 0.16–0.18.
- **What this settles.**
  - A guard that binds on every row is a different, worse optimizer. Cutting momentum
    to ~0.5 buys stability at 3–8× the error on the stable systems.
  - The single-batch β\* test is the wrong yardstick (F5 RESULT, "why it binds
    everywhere"), and F6 shows the cost.
  - Stretched N2 still has no stable, accurate SS-SPRING variant.
- **Still open, if Phase F continues:**
  - A guard that binds only in the pathological regime (F5 option 3: noise-corrected).
  - F3c rewind with F4d on (rewind only when carried/eps stays high; under F4d,
    healthy rows sit at max ≤ 4.5).
  - The fixed-momentum control (F5 option 1). It says how much momentum stretched N2
    tolerates, even though a fixed β_max is not acceptable as a method.
- `parse_eval_energies.py` and `divergence_check.py` now skip an unreadable .out file
  and name it instead of crashing. ln000's scratch mount failed on 2026-10-12 with
  ESHUTDOWN / EIO; ln002 was fine.
- **Open:** s0, s1 and s2 end at 18,931 / 18,571 / 15,764, and E15 s6 at 68,341.
  Probably probe NaN deaths (the safeguard and its sanitizer are off), but check
  the .out files.
- **Original F4d proposal: centre the Jacobian before the contraction.**
  - Cheapest form: compute the mean gradient m once per step (one vjp with ones/n).
  - Take the kernel of g(θ, x) = log ψ(θ, x) − ⟨stop_gradient(m), θ⟩, whose
    per-walker gradient is J_i − m.
  - The kernel then contracts already-centred rows. The existing centring afterwards
    becomes a harmless no-op.
  - Put it behind a flag, default off, in all four optimizers so benchmark arms stay
    comparable.

**F3c IMPLEMENTED (2026-10-07), NOT YET RUN: rewind when the cap keeps binding, and
guard the probe.**
- **Code** (`same_sampled_spring_unified.py`, keys in `default_config.py`, all inside
  the existing `safeguard`):
  - **Carried trigger.** `safeguard_carried_window` W (default 0 = off),
    `safeguard_carried_count` M (5), `safeguard_carried_k` K (10). Once the pre-cap
    carried/eps exceeds K on ≥M of the last W steps, the safeguard rewinds **at once**
    (no skip first). It restores the older snapshot, zeroes φ and φ_probe, and holds
    β ≤ 0.99 for 2000 steps. The hit window is then cleared. NaN counts as a hit.
  - **Snapshots predate the episode.** With the trigger on, no snapshot is taken while
    the window holds any hit.
  - **Probe guard** (always on with `safeguard`):
    - a non-finite probe residual rewinds at once;
    - a non-finite r_ip enters r_hat as 1, which is what `min(1, inf)` gives, so β
      cannot become NaN. The logged `probe_r_ip` stays raw.
  - New metrics: `sg_carried_count`, `sg_trigger_carried`, `sg_probe_bad`.
  - The F3 triggers (pre-clip > 3× median, bound ratio > 3) are unchanged.
  - Guard state gained a field (`carried_hits`). Checkpoints written by the F2
    safeguard-on replays will not reload into it. Plain checkpoints (all E-phase) do.
- **Tests:** 4 new unit tests (sanitised β on probe overflow; carried trigger rewinds
  without a skip and to a pre-episode snapshot; trigger off by default; non-finite
  probe rewinds), 64 update tests pass, mypy clean. A CPU smoke run with the trigger
  forced rewound every 4th step as configured, and reloaded from its own checkpoint.
- **Calibrate W/M first (zero GPU):** `python slurm/f2_replay_summary.py --sustained`
  on the F3b logroot (lead times) and on the F2 logroot (false alarms on the healthy
  safeguard-on replays). The defaults W=50, M=5 assume healthy >K rows stay isolated
  at ~0.1–0.5%. The readout also prints β (`mu`) in the onset table now, which checks
  the probe-NaN → β chain on the F3b arms.
- **Run:** `sbatch --export=ALL,SG_W=50,SG_M=5 slurm/f3c_n2_cap_rewind.sbatch`, the
  same six states as F3b, array 0-11:
  - arm 0: safeguard + carried trigger, no cap;
  - arm 1: the same plus `carried_cap=10`.
  - ~20–24 GPU-h. Logroot `phase_f/f3c_cap_rewind`.
- **Readout:** `python slurm/f2_replay_summary.py --carried --logroot
  .../phase_f/f3c_cap_rewind`. Compare the rate with F3b's no cap 5/6 and cap 4/5.
- **Reading the result.**
  - **Most arms finish:** check how many carried-triggered rewinds each needed.
  - **Rewinds repeat every few hundred steps and the run still fails:** the parameters
    degrade faster than a rewind undoes, and the next fix is per-walker gradient
    clipping.
  - **Arm 0 vs arm 1:** shows whether trimming adds anything once the rewind exists.

**F1b instructions, as originally written:** rerun the updated script on the same
logdirs and read the per-threshold table.
- **Survivors never cross some threshold T while diverged runs cross it well before
  their event:** F2's guard keys on ratio > T.
- **Otherwise:** drop the bound as a trigger, use the pre-clip-ratio trigger (F3)
  instead, and let F2 keep only the logging, the equation residual in particular. That
  residual measures float32 consistency directly instead of through a loose bound.

**F2 — Instrument SS-SPRING and add an exact-bound guard.** Code first, then ~2–3 GPU-h.

New metrics, all free or one extra jvp, from quantities `same_sampled_spring_unified.py`
already computes:
- the bound ratio;
- the equation residual ‖Aφ_k − ε̄ + λ(T+λ)⁻¹r‖/‖ε̄‖ (the one extra jvp);
- λ_max(T), tr(T), min(tvals) before clipping, and the count of eigenvalues below the
  damping;
- max/median per-walker ‖O_i‖², from the kernel diagonal;
- ‖Ō‖²/tr(T), which measures the cancellation when the uncentered kernel is centered;
- ‖A(βφ)‖/‖ε̄‖, the size of the carried momentum on fresh walkers;
- per-block ‖Δθ‖.

The guard, behind a flag that defaults to off so default runs stay bit-identical:
- If ‖φ_k‖ exceeds the bound, replace φ_k with the fresh μ=0 step (same
  eigendecomposition, one extra vjp), or redo that step in float64.
- There is no tuned threshold, because the bound is exact.
- Add no new optimizer-state fields, so existing checkpoints still reload.

The experiment: replay E14 s1 (first event 10,590) and E18 s2 (bound crossing ~10,630)
from their 10k checkpoints to ~16k, guard off and guard on — 4 runs.
- **First, check guard-off against the original `.out` energies.** If they part
  immediately, the instrumentation changed the rounding. Note it and lean on the event
  timing instead.
- **Readouts:**
  - the per-step ordering of residual, bound ratio, variance and energy around the event;
  - whether guard-on avoids the event, or recovers to baseline energy instead of reaching
    NaN.
- **If the numerics are confirmed, the structural fix** is to build T, A and Aᵀ from one
  materialized, centered per-walker Jacobian (N×P float32, ~3 GB at N=1000). Today T is
  an uncentered neural-tangents kernel that is double-centered after the fact, while A
  goes through a separate jvp path. Precedent: MinSR needs float64 for its small Gram
  eigenvalues to be reliable (Chen & Heyl 2024).

**F3 — Detect, skip or rewind, and reset momentum.** This is PaLM's recipe. The trigger
is the F2 residual, or a pre-clip step above 3× its trailing 500-step median (calibrated
above).

On a trigger:
1. Skip the step and keep φ.
2. If it recurs within ~100 steps, rewind to an in-memory snapshot at least 300 steps
   old.
3. Fold a new key into the MCMC RNG, zero φ and the probe state, hold β ≤ 0.99 for ~2k
   steps, then release.

Precedents:
- PaLM restarted ~100 steps before each loss spike and skipped 200–500 batches;
  replaying the same batches from an earlier checkpoint did not spike (Chowdhery et al.
  2023).
- SPAM resets momentum and then warms it back up (Huang et al. 2025).
- Adaptive restart for accelerated methods (O'Donoghue & Candès 2015).

Test it like F2, since runs are deterministic until the first trigger. Report trigger
counts per run as a stability metric.

**F4 — Give the β controller a stability channel.** This changes the method, so if it
is adopted, every system must be rerun.
- **(a) Noise-aware target.** Options, in decreasing ambition:
  - YellowFin's variance term, estimated from split-walker fresh steps (Zhang &
    Mitliagkas 2019);
  - an ASGD-style statistical margin (Jain et al. 2018);
  - at minimum, β = (1−cρ)/(1+cρ) with c > 1.
- **(b) Feedback on growth.**
  - Route r_ip > 1 into its own channel. Today's map sends r > 1 toward β → 1, the wrong
    way, so simply unclipping it is not enough.
  - Replace the log n/n gain with a CUSUM or EWMA with a floored constant gain
    (constant-gain stochastic approximation for tracking: Benveniste, Métivier &
    Priouret 1990).
  - Update (1−β) asymmetrically: ×4 on an alarm, ×0.95 per quiet window. This is the
    bold-driver pattern, as in K-FAC's Levenberg–Marquardt damping rule (Martens &
    Grosse 2015).
- **(c) Couple damping to β.**
  - PRIME-SR's Theorem 3.1 requires η₀ ≤ 2λ(1−μ)/C_g.
  - Holding η/(λ(1−β)) at SPRING(0.99)'s value gives λ = 2.5e-3 at β = 0.996.
  - It is one config value and the untested alternative to lowering eta. It is a design
    rule, not a predictor; §4 item 11 stands.
- Screen with the F6 branches first, then confirm with full runs.

**F5 — Stretched-geometry levers.** These change the protocol, so run all three arms if
any is adopted.
- **Clip per-walker Jacobian rows.** Clip ‖O_i‖ at 5× the median, centered like the E_L
  clip, or use Pathak & Wagner's (2020) node-distance weights. The closest precedent is
  PS-Clip-VMC, which clips both local energies and per-sample gradients. There, standard
  FermiNet on argon "exhibits a sharp increase in energy around step 55,000" and never
  recovers (Grohs & Nobile 2026).
- **Log-rescale the electron–nuclear inputs** to log(1+|r−R|)/|r−R|. PsiFormer found raw
  FermiNet features unstable for widely separated atoms (von Glehn, Spencer & Pfau 2023).
  vmcnet feeds raw r−R and |r−R| (`equivariance.compute_input_streams`).
- **Inter-atom MCMC moves.**
  - First log the per-walker electron count on each atom, to see whether electrons
    transfer between atoms at all at 4.0 Bohr. An acceptance of 0.47 does not show this.
  - If they don't, add nucleus-centred global single-electron jumps (Scherbela, Gao,
    Grohs & Günnemann 2025, who also train with SPRING).
  - Webber & Lindsey (2022) saw energy spikes when slow-mixing MCMC reached unexplored
    regions.
- **Median-centered clipping** (`clip_center: "median"`). PsiFormer calls the change
  "small but critical"; `N2_4.0.json` centers on the unclipped mean.

**F6 — Experimental designs, to keep GPU cost down.**
- **Event-triggered fixes (F2, F3):** deterministic replays of the failing seeds. Each run
  is its own control until the first trigger.
- **Continuous fixes (F4, F5):** branch from E14's 10k checkpoints, which come before all
  three first events (10.6k–14.3k).
  - Use ~4 fresh RNG keys per state × 10k steps, baseline vs fix, paired by state and
    key.
  - This needs a `fold_in(key, branch)` after reload, because reload restores the key
    (§7).
  - The baseline branches alone answer "hazard or doom": if every branch from s1's 10k
    state fails, the state was already doomed; if few do, it is a stochastic hazard.
- **Confirmation:**
  - full 100k with ≥8 fresh seeds at the E14 cell;
  - a no-regression check on N2-eq, CO and carbon/N/O, or for a safeguard, an offline
    replay showing it never fires there.

**F7 — Initialization** (the question raised 2026-09-25). Expect a modest effect at
most, since identical inits survive under SPRING(0.99), but it is cheap to settle.
- **Init-seed × MCMC-seed factorial.**
  - Add a `model_seed` used only for `slog_psi.init`, still consuming the key split so the
    MCMC stream is unchanged.
  - Cross E18's surviving s0 init with s2's stream, and vice versa.
- **Orthogonal gain 1 (or `xavier_normal`) on all kernels.** Config only.
  - The current init is orthogonal gain 2 on the unmixed, 2e-2e and orbital kernels.
    That is a weight variance of ≈4/n, 2× He's, and past the tanh order–chaos point σ_w=1
    (Schoenholz et al. 2017).
  - **Not He:** it is a ReLU prescription. With fan-in 8 and raw Bohr-scale inputs it
    saturates the first layer.
- **Orbital gain 1 alone.** This nearly just rescales ψ (≈c¹⁴), so it isolates the effect
  of SPRING's Euclidean terms: damping, the proximal term and the ℓ₂ cap break
  natural-gradient reparametrization invariance (Martens 2020).
- **A 5000-step KFAC warm start**, as in the SPRING paper's N2 runs. This campaign has
  never used one (§6).

**F8 — Lower priority.**
- **Held-out function-space trust region.** Hold out 64–128 walkers and cap η²·Var(O_Vφ)
  — the analogue of K-FAC's Fisher-norm cap (Ba, Grosse & Martens 2017) and of TRPO
  (Schulman et al. 2015). Or accept a step only if its reweighted overlap exceeds 0.98
  (Li et al. 2024).
- **Separate budget for the carried kernel part,** using ‖P_Kφ‖² = ‖φ‖² −
  (Oφ)ᵀ(T+λ)⁻¹(Oφ), which costs O(N²) from the existing eigendecomposition.
- **Long memory without amplification.** Options are QHM (Ma & Yarats 2019), AggMo (Lucas
  et al. 2019), or β≈0.99 dynamics plus tail-averaged parameters (Epperly, Goldshlager &
  Webber 2026).
- **K-FAC-style per-step (α, μ)** from a 2×2 model fitted on held-out walkers. On the
  method's own batch it trivially returns μ=0.
- **The older options stay valid as ablations:**
  - Cap β at 0.99. It tunes the knob Claim A leaves untuned.
  - Scale `norm_constraint` down with the learning-rate schedule.

**What each outcome means for the paper.**
- **F2/F3 fix it without touching the stable systems:** report SS-SPRING plus the
  safeguard as the method, state the safeguard in the method section, and present N2-4.0
  as a stability result.
- **Only F4 or F5 fixes it:** the method or the protocol changed, so every system is
  rerun.
- **Nothing fixes it:** report it as it stands (§10 item 3, last bullet).

**References** (checked 2026-09-25)
- SPRING and SR theory:
  - [SPRING](https://arxiv.org/abs/2401.10190)
  - [PRIME-SR](https://arxiv.org/abs/2604.18357)
  - [Goldshlager, Hu & Lin 2025](https://arxiv.org/abs/2508.21022)
  - [MinSR](https://arxiv.org/abs/2302.01941)
  - [Martens 2020](https://jmlr.org/papers/v21/17-678.html)
- Stochastic momentum:
  - [Loizou & Richtárik 2020](https://arxiv.org/abs/1712.09677)
  - [Bollapragada, Chen & Ward 2024](https://arxiv.org/abs/2206.07553)
  - [Kidambi et al. 2018](https://arxiv.org/abs/1803.05591)
  - [Jain et al. 2018](https://arxiv.org/abs/1704.08227)
  - [Lessard, Recht & Packard 2016](https://arxiv.org/abs/1408.3595)
  - [YellowFin](https://arxiv.org/abs/1706.03471)
  - [Benveniste et al. 1990](https://doi.org/10.1007/978-3-642-75894-2)
- Restarts and spikes:
  - [O'Donoghue & Candès 2015](https://arxiv.org/abs/1204.3982)
  - [PaLM](https://jmlr.org/papers/v24/22-1144.html)
  - [SPAM](https://arxiv.org/abs/2501.06842)
- Trust regions:
  - [K-FAC](https://arxiv.org/abs/1503.05671)
  - [Ba, Grosse & Martens 2017](https://jimmylba.github.io/papers/nsync.pdf)
  - [TRPO](https://arxiv.org/abs/1502.05477)
  - [Li et al. 2024](https://arxiv.org/abs/2404.09280)
- VMC robustness:
  - [Grohs & Nobile 2026](https://arxiv.org/abs/2606.26009)
  - [Pathak & Wagner 2020](https://arxiv.org/abs/2002.01434)
  - [PsiFormer](https://arxiv.org/abs/2211.13672)
  - [Scherbela et al. 2025](https://arxiv.org/abs/2504.06087)
  - [Webber & Lindsey 2022](https://arxiv.org/abs/2106.10558)
- Memory without amplification:
  - [QHM](https://arxiv.org/abs/1810.06801)
  - [AggMo](https://arxiv.org/abs/1804.00325)
  - [Epperly, Goldshlager & Webber 2026](https://arxiv.org/abs/2411.19877)
- Initialization:
  - [Schoenholz et al. 2017](https://arxiv.org/abs/1611.01232)
  - [He et al. 2015](https://arxiv.org/abs/1502.01852)
  - [Glorot & Bengio 2010](https://proceedings.mlr.press/v9/glorot10a.html)

### Phase G — COMPLETE: is stretched N2 a common failure on strongly correlated systems? (72 runs, read 2026-10-29)

**Report:** [Phase G — original SS-SPRING on strongly correlated systems](https://wandb.ai/ren27-university-of-california-berkeley/vmcnet-phase-g/reports/Phase-G-—-original-SS-SPRING-on-strongly-correlated-systems--VmlldzoxODIwNTIxNQ==)
(`slurm/report_g_strong_correlation.py`).

**Why.** SS-SPRING diverged on N2 at 4.0 Bohr (6/8 seeds, E14+E15) and on nothing else.
But one strongly correlated system was already a pass: the H4 square at 4.0 Bohr (D7,
0/5 diverged, −2.03421 Ha against the −2.0342 FCI/CBS of Lin, Goldshlager & Lin,
arXiv:2112.03491). Phase G asks whether the N2 failure is common on strongly correlated
systems or specific to that one. **The code is the original SS-SPRING:** `vmcnet/*.py`
was restored to d9605b5 (E14's commit) in e3a68e7 and tagged `ss-spring-original`, and
every script refuses to run on any other code. This removes every Phase F flag,
including F4d's `gram_center_first`; the F2-F6 sbatch files no longer run on master.

**What ran.** SS-SPRING (`ssu_defaults`, 5 seeds) and SPRING mu=0.99 (3 seeds, the
comparison arm, since most of these systems have no reference energy), E14's settings,
100k + eval, wandb project `vmcnet-phase-g`.

| | systems | eta | runs |
|---|---|---|---|
| G1 | N2 at 2.4, 2.8, 3.2, 3.6 Bohr (between N2-eq 2.016 and 4.0) | 0.002 | 32 |
| G2 | C2 at equilibrium (2.348 Bohr, multireference without stretching); CO stretched to 4.0 Bohr | 0.002 | 16 |
| G3 | H10 chain at 1.8 and 3.6 Bohr; H4 square at 1.0 Bohr | 0.02 | 24 |

**Pre-registered readouts.** Divergence fraction per system (5 seeds: 0/5 would occur
0.1% of the time at N2-4.0's rate, and bounds the per-seed rate below ~45%). Norm-cap
fraction over epochs 0-12k as an out-of-sample test of §4 item 15, predicting that
runs above ~60% diverge. Eval energy against SPRING(0.99).

**RESULT 1: the failure is not strong correlation.** (Originally titled "a stretched
heavy-atom multiple bond"; narrowed to "essentially N2-specific" by the G4/G5 follow-up
below.) Divergence (`divergence_check.py`):

| system | SS-SPRING | SPRING(0.99) | SS-SPRING healthy until (diverged seeds) |
|---|---|---|---|
| N2 2.016 (D10) | 0/3 | 0/3 | — |
| N2 2.4 | 0/5 | 0/3 | — |
| N2 2.8 | 0/5 | 0/3 | — |
| N2 3.2 | **1/5** | 0/3 | s0 15.5k |
| N2 3.6 | **5/5** | 0/3 | 13.0k-29.6k |
| N2 4.0 (E14+E15) | **6/8** | 0/3 | 11.2k-61.1k |
| C2 | 0/5 | 0/3 | — |
| CO 4.0 | **1/5** | 0/3 | s2 20.9k |
| H10 1.8 / 3.6 | 0/5 / 0/5 | 0/3 / 0/3 | — |
| H4 1.0 / 4.0 (D7) | 0/5 / 0/5 | 0/3 / 0/5 | — |

- On N2 it is a clean dose-response in bond length: onset between 2.8 and 3.2 Bohr,
  every seed by 3.6. 3.6 is worse than 4.0 (5/5 vs 6/8); within noise.
- The other strongly correlated systems are clean: C2 (a heavy-atom bond, but at
  equilibrium), stretched H10 and both H4 squares, 0/25 between them.
- CO at 4.0 Bohr, the isoelectronic twin of N2-4.0, fails less often (1/5) but does fail.
- SPRING(0.99) never diverges: 0/27 in Phase G, 0/3 more on N2-4.0. The failure is
  still SS-SPRING's (or high momentum's, per E16: SPRING at 0.995 fails 2/3 on N2-4.0).

**RESULT 2: where SS-SPRING survives, it ties or beats SPRING(0.99).** Eval energies,
SS-SPRING minus SPRING in mHa (negative = SS-SPRING lower), all n = 5 vs 3 unless noted:

| system | SS-SPRING [Ha] | SPRING(0.99) [Ha] | difference [mHa] |
|---|---|---|---|
| N2 2.4 | −109.48135 | −109.48032 | −1.03 ± 0.44 |
| N2 2.8 | −109.36975 | −109.36931 | −0.44 ± 0.57 |
| N2 3.2 | −109.27500 (n=4) | −109.27498 | −0.02 ± 1.56 |
| N2 3.6 | — (0 survivors) | −109.21422 | — |
| C2 | −75.91387 | −75.91510 | +1.23 ± 3.58 |
| CO 4.0 | −112.96877 (n=4) | −112.96886 | +0.08 ± 6.79 |
| H10 1.8 | −5.66327 | −5.66325 | −0.02 (tie; s.e.m. < 0.01) |
| H10 3.6 | −5.15493 | −5.15544 | +0.50 ± 0.39 |
| H4 1.0 | 0.175 mHa above FCI/CBS | 0.176 above | tie |

- No system is separated by more than ~2.3σ. N2 2.4 is SS-SPRING's best (−1.0 ± 0.4);
  H10 3.6 its worst (+0.5 ± 0.4).
- Survivors are healthy: eval variance 0.17-0.30 Ha² on the N2 and CO 4.0 survivors and
  0.08-0.10 on C2, the same scale as SPRING (0.18-0.26 and 0.10-0.13), unlike F6's
  2.6-53. So survival here means a
  sound wavefunction, not a run that limped to 100k.
- N2 3.2 and CO 4.0 means are survivor-only (4 of 5 seeds).
- H4 at 1.0 Bohr: both methods reach −1.43883 Ha, 0.175 mHa above the paper's CBS
  −1.4390, which has about that much basis-extrapolation uncertainty itself.

**RESULT 3: the cap-binding warning sign holds out of sample, as a risk factor only.**
Norm-cap fraction over epochs 0-12k, per SS-SPRING seed (* = diverged), from wandb
history (`norm_cap_applied`; this reproduces E15's logged 66.5/65.5%):

| system | SS-SPRING cap 0-12k [%] | SS-SPRING cap 8-10k [%] | SPRING cap 0-12k [%] |
|---|---|---|---|
| N2 2.4 | 46 42 45 47 53 | 0 | 31-38 |
| N2 2.8 | 48 53 48 62 56 | 1 | 33-38 |
| N2 3.2 | 83* 56 60 75 59 | 22 | 34-36 |
| N2 3.6 | 60* 99* 79* 99* 69* | 51 | 34-36 |
| N2 4.0 | 88* 68* 86* 66* 66 58 77* 93* | 45 | 33-34 |
| C2 | 25 25 23 25 30 | 0 | 11-14 |
| CO 4.0 | 58 61 58* 51 56 | 0 | 35-39 |
| H10 1.8 / 3.6 | 17-21 / 7-8 | 0 | 16-18 / 8-9 |
| H4 1.0 | 7-9 | 0 | 7 |

- On the 45 Phase G SS-SPRING runs: AUC 0.97. "> 60% diverges" catches 6/7 with 4 false
  alarms in 38; "> 65%" catches 5/7 with 1. CO 4.0 s2 died at 58%, and N2 3.2 s3
  survived at 75%. Same verdict as §4 item 15: a strong risk factor, not a threshold.
- The cleaner signal is late cap binding: SS-SPRING is still capped at epochs 8-10k only
  on the N2 geometries that fail (22% at 3.2, 45-51% at 3.6-4.0), and nowhere else.
  CO 4.0 is the exception: 0% late, yet one seed failed.
- SS-SPRING's squared step norm before the cap is larger than SPRING's everywhere
  (median at 8-10k: 4.0e-4 vs 2.5e-4 at N2 2.4, up to 9.8e-4 vs 3.6e-4 at 3.6) and
  grows with bond length on N2 up to 3.6 (4.0: 9.3e-4). Its beta is 0.996 on the heavy-atom systems and 0.993-0.994 on hydrogen.

**What this settles.**
- ~~The paper sentence becomes: SS-SPRING is stable on every system tested except
  stretched heavy-atom multiple bonds — N2 from ~3.2 Bohr and CO at 4.0.~~ Superseded:
  use the G4/G5 sentence below.
- "Strongly correlated systems" is the wrong scope for the failure (§4 item 16).
- *How computed:* divergence from the slurm .out files (`divergence_check.py`, NaN marker
  and 100-epoch blocks); eval energies from `parse_eval_energies.py` (20k eval epochs,
  blocked errors, mean ± s.e.m. over seeds, Welch-style combined s.e.m. for the
  difference); cap fractions from wandb history at its ~10-step logging. Only H4 1.0
  has a reference energy; N2's spectroscopic curve values were not pinned.
- **Corrected 2026-11-13 by G4/G5 below:** the first bullet's "stretched heavy-atom
  multiple bonds" was too broad. Its evidence beyond N2 was one CO seed. At matched
  stretch ratios C2 never diverges and CO rarely does, so the failure is essentially
  N2-specific.

### Phase G follow-up — G4/G5: is it N2, or any stretched dimer? (69 runs, read 2026-11-13)

**Report:** the Phase G report above, sections "Stretch ratio across N2, C2 and CO", "G4"
and "G5".

**Why.** The PI's challenge to Phase G: apart from N2, the only failure was one CO seed
at 4.0 Bohr, C2 was only run at equilibrium, and CO at one stretched point. So "N2
only" and "any stretched dimer" were not separated. G4 and G5 stretch C2 and CO to the
**same multiples of their own equilibrium bond** as the N2 scan points (1.39x, 1.59x,
1.79x, 1.98x of the presets' equilibria: N2 2.016, C2 2.348, CO 2.173 Bohr), with the
same original code, arms and settings as G1-G3. G5 also added SS-SPRING seeds 5-9 at
CO 4.0 (1.84x), pooling with G2's seeds 0-4. Pre-stated reading: C2 and CO clean while
N2 fails = N2-specific; all three fail as they stretch = stretched dimers in general;
C2 fails but CO does not = bond type (homonuclear) matters.

**Script bug, fixed:** G5's first submission lost indices 32-36 (the extra CO 4.0 seeds)
at startup to an unbound `SYS_I` under `set -u`. Fixed in 07391a9 and resubmitted as
job 41036763; the failed .out files were moved aside on Savio, not parsed.

**RESULT: the failure is essentially N2-specific.** SS-SPRING diverged / seeds, by
stretch ratio (SPRING(0.99) 0/3 at every point of every molecule, 0/24 in G4/G5):

| stretch (x own equilibrium) | N2 | C2 | CO |
|---|---|---|---|
| 1.00 | 0/3 (D10) | 0/5 (G2) | 0/3 (D10) |
| 1.19 | 0/5 | — | — |
| 1.39 | 0/5 | 0/5 | 0/5 |
| 1.59 | **1/5** | 0/5 | 0/5 |
| 1.79 | **5/5** | 0/5 | 0/5 |
| 1.84 | — | — | **2/10** (G2 s0-4 + G5 s5-9) |
| 1.98 | **6/8** (E14+E15) | 0/5 | **1/5** |

- **N2 is in a different class.** At 1.79x, N2 5/5 against 0/5 for both C2 and CO
  (one-sided Fisher p = 0.004 each). Pooled over 1.59x and above: N2 12/18, CO 3/25
  (p = 3e-4), C2 0/15.
- **CO fails rarely, and only at the longest stretches:** 0/15 up to 1.79x, then 3/15
  at 1.84-1.98x. The extra CO 4.0 seeds failed 1/5 again (s8, healthy until only
  6.8k), so pooled 2/10: a real low rate, not a fluke. CO vs C2 is not significant
  (3/25 vs 0/15, p = 0.23).
- **C2 never fails, 0/20 stretched up to 1.98x** (0/25 with equilibrium).
- So it is neither "stretched dimers in general" (C2 is clean) nor "stretched
  heavy-atom multiple bonds" as a class (CO is rare, C2 none). N2 and CO are
  isoelectronic triple bonds, so electron count and bond order alone do not explain
  the gap. Why N2 is different is open.

**Energies: still ties.** SS-SPRING minus SPRING(0.99), mHa (CO 1.98x survivor-only, n=4):

| stretch | C2 | CO |
|---|---|---|
| 1.39 | −4.90 ± 8.32 | +0.41 ± 1.08 |
| 1.59 | −0.45 ± 4.74 | −1.44 ± 3.34 |
| 1.79 | +1.81 ± 4.97 | −3.61 ± 6.85 |
| 1.98 | +2.37 ± 1.87 | −9.62 ± 9.24 |

None exceeds 1.3σ. Seed-to-seed spread is large on the stretched geometries for both
methods (C2 1.39x: SPRING's 3 seeds span 23 mHa, SS-SPRING's 5 span 18; CO 1.98x: 30 vs
12), so these geometries are harder for everything, not just for SS-SPRING.

**Cap binding: late binding separates N2, early binding does not.**
- C2: 16-33% capped over epochs 0-12k at every stretch, 0% at 8-10k. Below every N2
  survivor.
- CO: 43-74% over 0-12k, the same range as N2 at matching ratios (N2 1.39x: 48-62%).
  But late binding (8-10k, mean over seeds) is 0-10% on CO, against 22-51% on the N2
  geometries that fail. The CO 4.0 s8 failure's 99% is partly circular: it lost health
  at 6.8k, inside the window.
- On G4/G5 alone the early cap fraction does not separate: the 2 diverged runs sit at
  61% and 99%, and 11 of 43 survivors are above 60%. §4 item 15's verdict (risk factor,
  not threshold) stands, and weakens further off N2.

**What this settles.**
- The paper sentence becomes: SS-SPRING diverges reliably on stretched N2 (from ~1.6x
  its equilibrium bond, every seed by 1.8x) and occasionally on CO at 1.84-1.98x
  (3/15). At the same stretch ratios C2 never diverged (0/20), and SPRING(0.99) never
  diverged on any system. Where SS-SPRING is stable it ties SPRING(0.99) without
  tuning.
- *How computed:* as Phase G. Divergence from the .out files; eval energies from
  `parse_eval_energies.py`; cap fractions via `slurm/g_backfill_divergence.py`; Fisher
  exact tests one-sided on diverged/survived counts.

### Phase H — H1: is the probe slowed by the moving system? (frozen-θ Kaczmarz++, read 2026-11-08)

**Report:** [H1 — frozen-theta Kaczmarz++ on a diverging stretched-N2 run](https://wandb.ai/ren27-university-of-california-berkeley/vmcnet-phase-h/reports/H1-—-frozen-theta-Kaczmarz++-on-a-diverging-stretched-N2-run--VmlldzoxODI3NDg3MQ==)
(`slurm/report_h1_frozen.py`; runs logged by `slurm/h1_log_to_wandb.py`, project
`vmcnet-phase-h`). The frozen Gram's min eigenvalue is −0.0055 to −0.006 with ~340–370
eigenvalues below the damping at *every* snapshot, healthy included; its max eigenvalue
rises 3,373 (healthy) → 4,608 (−500) → 6,291 (−20).

**Why.** F4d showed the in-run probe growing over the last ~30 rows before every event
while β stayed frozen. H1, framed before the runs: θ changing every step slows the
probe, the controller answers with more β, and the high β diverges. **Prediction:**
Kaczmarz++ on the system frozen at a snapshot converges at the run's β near the event,
while the run's own probe stalls and its β rises.

**What ran.** `h1_n2_dense_replay.sbatch` replayed E14 s0 and E15 s7 from 10k (original
code, E14 flags, checkpoint every 50). E14 s0's first event came at 14,319; it never
NaN'd and ran to 16k at about −105.8 Ha. E15 s7 had no event by 16k. `h1_frozen_probe.py`
froze E14 s0 at 9,999 and at event −500/−200/−50/−20: 3,000 steps of the module's probe
recursion on 1,000 fresh MCMC walkers per step, with β fixed at 0.99, 0.995 and the run's
β, plus a fresh adaptive controller, 2 targets each.

**RESULT: H1 not supported.**
- Healthy: the frozen probe contracts, g ≈ 0.998/step (−2.6 decades) at every β. The
  fresh controller picks β 0.992, below the run's 0.996.
- From event −500 on, the frozen probe **diverges at every β**: g 1.044–1.046 (−500),
  1.040–1.041 (−200), 1.051–1.061 (−50), 1.13 (−20), growing until float32 overflow.
  g differs by ≤ 0.02 between β 0.99 and the run's β. The fresh controller goes to
  β = 1.0, because r_ip > 1 is clipped to 1.
- Over the same epochs the run's own probe had r_ip 0.95 (−500), 1.02 (−200), 2.0 (−50)
  and 21.8 (−20). The run's median β stayed at 0.9955–0.9959; it never rose.
- **Open:** at 13,799 the moving system's probe contracts where the frozen one grows 4%
  per step, which a linear recursion's initial state cannot explain. Not yet ruled out:
  float32 error in the uncentred Gram (master lacks F4d; Phase F saw min eigenvalues
  −0.005 to −0.010, below the 1e-3 damping). **Next:** the frozen run in float64 at
  event −500; snapshots between 10k and 13.8k to find the onset; the saved time series
  and Gram spectrum.

### Phase I — I2 READ 2026-12-16 (prediction (b) FAILED, fix as proposed is dead); I1 not yet read: does the probe use the wrong Kaczmarz++ step? (written 2026-12-06)

**Why.** SPRING's step is a product, eta = eta1 · eta2: a natural-gradient step times a
Kaczmarz++ step (arXiv:2508.21022 eqs. 93–95). Only the product enters the main
iteration. The probe has to pick a split, and with `probe_lr` = eta it picks eta1 = 1.
Linearised about a solution, with P_S = J_S⁺J_S:

    main :  φ' = β(I − P_S)φ + J_S⁺[L J e]_S ,   e' = e − eta φ'
    probe:  φ' = β(I − P_S)φ + J_S⁺[  J e]_S ,   e' = e − probe_lr φ'

L f = −½∇²f − ∇logψ·∇f maps a move f of log|ψ| to the change of the local energy. The
probe is the main iteration with L replaced by the identity. If L ≈ h along the
directions the optimizer moves in, the two match when `probe_lr = eta_applied · h`:
eta1 = 1/h, eta2 = eta·h, and h is an energy in Hartree (eta is an imaginary-time step).
The probe as run assumes h = 1 Ha. E17 already shows β rising as the probe step falls
(1 − β: 0.004 → 0.002 for eta 0.002 → 0.0005), so h ≫ 1 would mean the probe certifies
more momentum than the main iteration tolerates. **[Corrected 2026-12-16: I2 shows the
opposite on frozen N2-eq, CO and N2-4.0 — the controller's β RISES with the probe step.
E17's trend is not a probe-step effect. See I2 RESULT below.]** **This is a hypothesis; nothing below
has been measured on N2.**

**Proposed fix if it holds (no new hyperparameter):** `probe_lr = eta_applied · ĥ`, with
ĥ measured in-run every `lb_window` steps by one extra local-energy evaluation.

**Prediction, fixed before the runs.** (a) ĥ along the applied update is clearly larger
on N2-4.0 at 10k than on N2-eq and CO at 10k, and rises along the N2 bond scan. (b) On
the frozen 10k systems the controller's β falls as the probe step rises, reaching
≤ 0.99 on N2-4.0 at the matched step (E16: 0.995 diverges 2/3, 0.99 survives) while
staying ≈ 0.995 on N2-eq and CO. **Either failing kills the fix:** equal ĥ across
systems cannot separate them (β ≈ 0.996 is what wins on N2-eq and CO), and a β that
does not fall with the probe step cannot be lowered this way whatever ĥ is.

**What is ready.**
- `vmcnet/updates/energy_scale.py` (+ `tests/units/updates/test_energy_scale.py`): the
  estimators. `cov(f, Lf)/var(f)` with Lf the parameter-JVP of the local energy, and
  the Dirichlet form ½E|∇f|²/var(f). Tested on the harmonic oscillator, where the
  energy scale along each parameter is an exact Hermite eigenvalue (2 and 1).
- `slurm/i1_energy_scale.py` / `.sbatch` (**I1**, 19 tasks, ~4 GPU-h): at a checkpoint,
  rebuilds the run's own update and measures ĥ along it (and along the momentum, the
  fresh part, the probe's directions and a random direction) on the walkers that built
  the step and on held-out walkers, by linear response and by finite difference of the
  actual step, with and without the run's clipping. Cells: N2-4.0 E14 s0–s2 and its
  SPRING(0.99) arm, N2-eq and CO D10 s0–s2, the G1 bond scan, C2 4.66, CO 4.31, all at
  10k, plus the H1 dense replay from event −2000 to −20.
- `slurm/i2_probe_step_calibration.sbatch` (**I2**, 18 tasks, ~8 GPU-h):
  `h1_frozen_probe.py --probe-lr-mult {1,3,10,30,100,300}` on N2-4.0, N2-eq and CO
  frozen at 10k. Gives β(probe step) for a fresh controller and whether the run's own β
  still contracts at each step. In these runs `probe_lr` is 0.002 and the applied step
  at 10k is 0.001·cap, so the matched multiplier is m* = 0.5·cap·ĥ.

**Local check (LiH, 200 walkers, small FermiNet; a toy, not evidence about N2).**
- Finite difference and linear response agree on held-out walkers (2.05 vs 2.06, 2.29
  vs 2.30, 2.28 vs 2.29 Ha at three checkpoints), so the step is in the linear regime
  and the JVP is right.
- ĥ along the update is 2.1–2.3 Ha at all three checkpoints (SPRING(0.99): 2.1), 2–4×
  a random direction (0.5–1.0 Ha). With the run's clipping it is 1.6–1.7.
- **The Dirichlet form is invalid for fermions.** It reads 1.4–1.8× high: any direction
  that moves the nodes has f ~ 1/d near the node, so ψ²|∇f|² is not integrable. Use the
  linear-response value; `dir` stays in the output as a diagnostic only.
- **β against the probe step, frozen at the last checkpoint (run's probe step 0.02, 3
  targets, 2,000 steps):** the fresh controller picks β 0.9917 at 0.1×, 0.9849 at 1×,
  0.9857 at 10×. β falls up to the run's step and is **flat above it**, which is the
  wrong shape for prediction (b). At 50× (probe step 1.0) the probe **diverges** at the
  run's β (g 1.022/step) and the fresh controller goes to **β = 1.0**, because r_ip > 1
  is clipped to 1. So a matched probe step that makes the probe unstable would raise
  momentum under the present controller; the fix needs a controller that lowers β on
  r_ip > 1. One toy system; I2 measures the same curve on N2-4.0, N2-eq and CO.

**Not explained by this hypothesis:** H1's frozen probe diverges at every β, 0.99
included, at step 0.002 from event −500 on. A smaller step cannot destabilise a linear
recursion, so the step mismatch could explain how the run reaches that state, not the
state itself.

**I2 RESULT (read 2026-12-16; 18 tasks, θ frozen at 10k, 3,000 steps, 2 targets).**
β chosen by a fresh controller, and the per-step factor g of the held-out residual at
fixed β (g > 1 = growing):

| probe step | CO: β / g(0.99) / g(run) | N2-eq: β / g(0.99) / g(run) | N2-4.0: β / g(0.99) / g(run) |
|---|---|---|---|
| 0.002 (as run) | 0.9921 / 0.9981 / 0.9981 | 0.9922 / 0.9981 / 0.9980 | blow-up, see below |
| 0.006 | 0.9962 / 0.9998 / 0.9998 | 0.9964 / 0.9998 / 0.9998 | 0.9965 / 0.9998 / 0.9998 |
| 0.02 | 0.9965 / 0.9998 / 0.9998 | 0.9969 / 0.9999 / 0.9999 | 0.9972 / 0.9998 / 0.9998 |
| 0.06 | 0.9972 / 0.9998 / 0.9997 | 0.9971 / 0.9999 / 0.9998 | 0.9991 / 0.9998 / 0.9997 |
| 0.2 | 0.9998 / 0.9997 / **1.0020** | 1.0000 / 0.9997 / **1.0017** | 1.0000 / **1.0126** / **1.0165** |
| 0.6 | 1.0000 / **1.0103** / **1.0134** | 1.0000 / **1.0086** / **1.0117** | blow-up (g 1.36) |

- **Prediction (b) failed on all three systems.** β rises with the probe step (0.992 →
  0.996 → 0.997) and goes to 1.0 once the probe is unstable (r_ip > 1 clipped to 1).
  It never falls. By the kill condition written above, **`probe_lr = eta·ĥ` with the
  present controller is dead whatever ĥ is**: a larger probe step can only raise
  momentum. The LiH toy showed the same shape. Entered as §4 item 17.
- **Why β rises (inference from the drop column, not tested):** at 0.002 the probe is
  still contracting after 3,000 steps (g 0.998, −2.5 decades). At ≥ 0.006 it reaches
  about −3 decades sooner and then sits there (g 0.9998). The controller reads that
  plateau as slow convergence and raises β. So above the as-run step β tracks how soon
  the residual stops falling, not a contraction rate.
- **The run's β does have a step limit, and N2-4.0's is lower.** At the run's β
  (0.996) every system contracts at step 0.06 and grows at 0.2. At β = 0.99 CO and
  N2-eq still contract at 0.2 and grow at 0.6; N2-4.0 already grows at 0.2, at
  1.3–1.7% per step — the rate CO and N2-eq reach only at 0.6. So stretched N2
  tolerates roughly a 3× smaller Kaczmarz++ step at a given β. This is the direct form
  of the hypothesis and it is the part that survived.
- **What that needs from I1.** The applied step at 10k is 0.001·cap, so the main
  iteration reaches the 0.06–0.2 edge only if ĥ·cap is roughly 60–200 Ha. LiH gave
  2 Ha. If I1 gives a few Ha on N2-4.0, the main iteration sits 10× or more inside the
  stable range and the step mismatch is not the cause.
- **Anomaly, unexplained:** N2-4.0 at the as-run step 0.002 blew up at g 1.58 on every
  arm, while 0.006–0.06 on the same checkpoint contract and H1 saw clean contraction
  (g 0.998) at this checkpoint and step. The 0.6 row is as violent (g 1.36). CO and
  N2-eq grow by ~1% per step when unstable, never like this. A probe step cannot
  explain it (the MCMC seed is the same across tasks). Do not read the 0.002 and 0.6
  N2-4.0 rows as stability measurements until the saved time series
  (`res_hold`, `gram_min`, `gram_max`, `accept` in the .npz) show what happened.

**I1, PARTIAL (read 2026-12-16): only 1 of 19 tasks has output, C2 4.66 (G4 s0, 10k).**
The other 18 (every 14-electron system) left no .npz. **Cause confirmed: GPU
out-of-memory** in the local-energy JVP at `--batch-size 250` (one 8.7 GB allocation).
Resubmitted 2026-12-16 with `BATCH=100` (job 43378372, tasks 0–14 and 16–18); not
yet read.
- **C2 4.66: ĥ along the update = 7.9 ± 0.4 Ha on held-out walkers**, finite
  difference 7.9 (identical), 6.8 with the run's clipping, 1.8 along a random
  direction. cap = 1.0, eta = 0.001, so the matched step is 0.0079, 4× the probe's.
  The Dirichlet value is 45 (5.6× high; invalid for fermions, as on LiH).
- **0.008 is 8–25× inside the stable range I2 found (edge 0.06–0.2 at the run's β),
  and at that step the controller gives β ≈ 0.996, the same as today.** For the
  scalar-ĥ form of the hypothesis to explain stretched N2, ĥ there would have to be
  8–25× C2's. Not measured yet; nothing suggests it.

**I1 RESULT (read 2026-12-17, job 43381302, 18/19 cells; `--summary` output): prediction
(a) FAILED — ĥ FALLS with stretch, and the scalar energy-scale form of the hypothesis is
dead.** ĥ = linear-response energy scale along the applied update on held-out walkers
(finite difference agrees to ≤ 1% in every cell, so the step is linear everywhere):

| cell (10k unless noted) | SS-SPRING diverged | ĥ_update (Ha) | matched step eta·cap·ĥ | (1−β)/eta2 |
|---|---|---|---|---|
| N2-eq, s0–s2 | 0 | 12.5 / 14.1 / 13.1 | 0.013–0.014 | 0.25–0.31 |
| CO-eq, s0–s2 | 0 | 12.9 / 13.7 / 13.2 | 0.013–0.014 | 0.25–0.31 |
| N2 2.4 / 2.8 | 0/5, 0/5 | 11.4 / 11.4 | 0.011 | 0.33–0.35 |
| N2 3.2 | 1/5 | 9.4 | 0.009 | 0.36 |
| N2 3.6 | 5/5 | 7.3 | 0.007 | 0.62 |
| N2-4.0, E14 s0–s2 | 6/8 | 5.1 / 7.6 / 7.3 | 0.005–0.008 | 0.56–0.84 |
| C2 4.66 | 0/20 (G4) | 7.9 | 0.008 | 0.45 |
| CO 4.31 | rare (G5) | 7.55 | 0.0076 | 0.48 |
| SPRING(0.99): N2-eq / N2-4.0 | 0 / 0 | 15.2 / 10.2 | 0.015 / 0.010 | 0.66 / 0.98 |

- **Opposite sign to the prediction.** ĥ falls monotonically along the N2 bond scan
  (13 → 11.4 → 9.4 → 7.3 → 5–7.6 Ha), so N2-4.0's matched Kaczmarz++ step is the
  *smallest* of all cells, not the largest. Within N2 it tracks the divergence rate, but
  C2 4.66 (7.9) and CO 4.31 (7.55) sit at N2-3.6's value and do not diverge, so ĥ is
  not the discriminator (same kill logic as I3's).
- **Far from the edge everywhere.** Matched steps are 0.004–0.015, 2–7× the probe's
  0.002 and 4–50× below I2's stability edge (0.06–0.2 at the run's β). The I2 threshold
  for this idea (ĥ·cap ≈ 60–200 Ha) is missed by ~10× on every cell. With I2 (β at
  probe step 0.006 is 0.9965 on N2-4.0, as today) a correctly set separate Kaczmarz++
  step would not lower β. **The step mismatch is real (2–7×) and harmless.**
- **(1−β)/eta2** (momentum memory per relaxation time along the update) is *larger* on
  N2-4.0 than on N2-eq/CO: in step-normalised units stretched N2's momentum is less
  aggressive, not more.
- Clipping lowers ĥ by 10–30% everywhere; held/build variance of f ≈ 1.6–2.0
  everywhere. Neither separates the systems.
- **New: the approach to the H1 event (E14 s0, NaN at 14,319).** ĥ_update is flat at
  7–9 Ha from event −2000 to −200, then **4.8 at −50 and 0.27 at −20**. At −50 the
  probe's φ has already collapsed (0.29–0.34 Ha) while its error direction has not
  (3.5–4.1); at −20 update, momentum and probe φ are all ≈ 0.3 Ha, the fresh part 2.8,
  a random direction unchanged (6.5); energy variance 0.46 → 1.13; held/build 0.995
  (a collective direction, not a few walkers). Reading: in the last ~50 epochs the step
  is momentum carried along a direction the local energy barely responds to — a *soft*
  mode with almost no restoring force, the opposite of the stiff-mode overshoot the
  probe-step hypothesis needs. It appears ≤ 200 epochs before the event, so it is a
  trigger-phase signature, not an early precursor. One trajectory; e15s7 has no
  checkpoint this close to its event.

**The N2-4.0 blow-up at the as-run step (I2 task 0), from its time series.** Not a
single event: all six probes, β 0.99 included, grow steadily at ~1.5× per step from
the start and overflow at step 123. Over those steps the Gram's min eigenvalue is
−0.0155 to −0.0163, 16× the 1e-3 damping and ~3× more negative than H1 recorded on
this checkpoint (−0.0055 to −0.006); max eigenvalue 3,250–5,130; acceptance 0.47. A
growth factor of 1.5 at β ≈ 0.99 needs the sampled operator to over-project by ~2.6×
in some direction, which exact arithmetic forbids (P_S is a contraction). So this row
is a breakdown of the float32 Gram solve, the Phase F mechanism (master lacks F4d),
and says nothing about the probe step.

**Gram spectrum per I2 file (medians over each task's steps, read 2026-12-16).** The
first cross-system look at the Gram in this campaign:

| system at 10k | gram_max | gram_min | # < damping | gram_min / damping |
|---|---|---|---|---|
| N2-eq (6 tasks) | 422 | −0.0011 | 391–392 | 1.1 |
| CO (6 tasks) | 464 | −0.0025 | 347 | 2.5 |
| N2-4.0 (5 tasks) | 3,650–3,660 | −0.0083 | 330 | 8.3 |
| N2-4.0, task 0 (blew up) | 3,617 | −0.0159 | 321 | 15.9 |

- **Stretched N2's Gram is ~8× larger** than N2-eq's or CO's at the same epoch, with
  the same absolute damping 1e-3 on all three, so damping/gram_max is 2.7e-7 against
  2.2–2.4e-6. Its float32 negative floor is 8× the damping; N2-eq's is 1.1×.
- **Task 0 had twice its siblings' floor** on the same checkpoint (−0.016 vs −0.008;
  H1 recorded −0.006), and is the one that diverged at every β. So the float32 Gram
  error on this state varies ~3× from job to job, and the L-free probe tips over
  somewhere between 8× and 16× the damping. gram_max also differs slightly between
  the N2-4.0 tasks (3,617–3,662) but not between CO's, so the N2-4.0 walker paths
  were not identical across jobs. Node not yet checked.
- The 0.6 task had the normal floor (−0.0083) and still overflowed at step 157: that
  row is a genuine large-step instability, far faster than CO's or N2-eq's at 0.6.
- One checkpoint per system. Known limits: F4d already removed the float32 floor and
  6/6 replays still failed, so the floor alone is not the cause; and within the H1
  replay gram_max doubled (3,373 → 6,291) while gram_min stayed at −0.006.

**I3 (written 2026-12-16, not run): is the Gram scale a discriminator, and where does
it come from?** `slurm/i3_gram_scale.py` / `.sbatch` (21 tasks, ~1 GPU-h, no local
energies so no OOM risk): 50 MCMC blocks per checkpoint, the module's own Gram, at
every geometry with a known divergence rate — N2 at eq/2.4/2.8/3.2/3.6/4.0, CO at
eq/3.02/3.45/3.88/4.31, C2 at 3.26/3.73/4.19/4.66 — plus the SPRING(0.99) and PRIME-SR
arms on N2-4.0 and the H1 replay towards the event. Records the spectrum, the top
eigenvector's localisation over walkers, the per-walker row-norm tail, the
(mean/spread)² of the Jacobian, and log|ψ| of the largest-row walker.
- **Prediction, fixed before the run:** gram_max is high where SS-SPRING fails (N2
  from 3.2) and low where it does not (all C2, CO up to 3.45). **Kill:** C2 4.66 or
  CO 4.31 as high as N2-4.0.
- **What it decides:** a top eigenvalue carried by a few low-|ψ| walkers points to
  clipping per-walker Jacobian rows (Phase F lever F5, never run); a delocalised one
  points to relative rather than absolute damping.
- Local check (LiH, 200 walkers): runs; there the top eigenvector puts 31% of its
  weight on one walker whose log|ψ| is 3.2 below the median, and the worst block's
  gram_max is 12× the median block's.

**Where Phase I stands.** The probe-step fix is dead (I2). The scalar energy scale
is small where measured (C2). Two things remain: (1) ĥ on N2-4.0, N2-eq and CO, which
needs only a resubmission; (2) the stiff-mode form of the hypothesis, which a scalar
ĥ cannot test — a frozen recursion with L inside the probe
(φ' = β(I − P_S)φ + J_S⁺[L J e]_S, e' = e − eta φ') finds the most unstable mode of the
linearised main iteration. Against (2): the L-free probe already diverges on stretched
N2 (F4d replays, H1 from event −500, and the row above), which points at P_S, not L.

**I4 (written 2026-12-16, not run): full 100k N2-4.0 runs with the damping tied to
the Gram scale.** Decision 2026-12-16 (user): go straight to the full system and park
the frozen-checkpoint steps.
- **Change:** new SS-SPRING option `relative_damping` (default 0 = off, step
  bit-identical). When > 0, the main and probe dampings are
  `max(absolute, relative_damping · gram_max)`. I4 uses 2.4e-6 = 1e-3 / 422, the
  default damping as a fraction of N2-eq's Gram scale: N2-eq unchanged, CO 1.1e-3,
  N2-4.0 ≈ 9e-3 (at its float32 floor instead of 8× below it).
- **Logging:** every SS-SPRING run now logs `gram_max`, `gram_min`, `damping_eff`,
  `gram_top_weight` and `gram_row_ratio` per epoch, so I4 carries I3's measurement
  along the real trajectory.
- **Runs:** `slurm/i4_n2_gram_damping_100k.sbatch`. Tasks 0–7: relative damping,
  seeds 0–7, paired with E14 s0–s2 and E15 s3–s7 (6/8 diverged; E14's three at
  17.3k–23.6k). Tasks 8–9: unchanged control, seeds 0–1, for the Gram trace up to the
  event. Otherwise the E14/E15 protocol. Up to ~170 GPU-h; first pass
  `--array=0-2,8`.
- **Reading, fixed before the run:** 0–1 of 8 diverge → it stabilises the cell; ≥4 →
  dead as a fix; 2–3 → ambiguous. A stable arm must also match E14's SPRING(0.99)
  eval energy (14.990 mHa) — F6 was stable and 3–8× less accurate, and was rejected.
  Readout: `python slurm/divergence_check.py --experiment I4`.
- **Odds, stated before the run:** roughly 1 in 3. Against it: F4d removed the float32
  floor and replays still failed, and the Phase F precursor analysis found the floor
  to be a constant background. For it: nothing before today scaled the damping with
  the Gram, and the Gram scale is the first quantity that separates N2-4.0 from the
  healthy systems at a healthy checkpoint.
- Checked locally: 8 new unit tests (written first, seen to fail), 27 SS-SPRING unit
  tests and the integration test pass; a real LiH `vmc-molecule` run with the flag
  logs damping_eff = relative_damping × gram_max. Pre-existing and unrelated:
  `test_minsr_momentum.py::test_trajectory_matches_the_paper_convex_combination[0.5]`
  fails at 1.4e-5 relative with or without this change.

**I4 RESULT (read 2026-12-17, `divergence_check.py --experiment I4`): STABILITY
CRITERION MET, 0/8 diverged; eval energies not yet read.**

| arm | seeds | diverged | detail |
|---|---|---|---|
| Gram-tied damping | 0–7 | **0/8** | all reached 100,000 |
| absolute damping (control) | 0–1 | **2/2** | NaN at 24,857 and 28,622; healthy until 19.9k and 15.0k |
| absolute damping (E14+E15) | 0–7 | 6/8 | — |

- **Pre-registered reading: 0–1 of 8 → it stabilises the cell.** Same seeds, same
  code, same week: the control fails 2/2 and reproduces E14 (17.3k–23.6k), so the
  difference is the damping and not a change in code or cluster. Pooled, absolute
  damping fails 8/10 against 0/8; Fisher exact, one-sided, p ≈ 0.001.
- **Accuracy, from training energies only (not the criterion).** Last training block,
  mHa above −109.2021: 18.9, 13.3, 11.9, 11.6, 12.1, 10.5, 9.9, 10.7 for seeds 0–7
  (mean 12.4). Baselines on this cell, eval: SPRING(0.99) 23.7 / 10.2 / 11.0 (mean
  14.99), PRIME-SR 18.8 / 17.6 / 16.4, the two SS-SPRING survivors of E15 12.3 ± 0.8.
  So no sign of F6's 3–8× loss. Seed 0 is the worst seed in every arm.
  **The verdict needs the eval energies:**
  `python slurm/parse_eval_energies.py --experiment I4` (I4 registered 2026-12-17).
- **EVAL ENERGIES (read 2026-12-17): ACCURACY CRITERION MET.** Gram-tied damping,
  8 seeds: **11.759 ± 1.018 mHa** above reference, worst 18.760 (seed 0, the worst
  seed in every arm). Against, on the same cell: SPRING(0.99) 14.990 ± 4.383 (n=3),
  PRIME-SR 17.606 ± 0.714 (n=3), SS-SPRING survivors of E15 12.272 ± 0.807 (n=2).
  Not distinguishable from SPRING(0.99) or from the old SS-SPRING survivors; about
  6 mHa below PRIME-SR. Both pre-registered criteria are now met on this cell.
- **This is not a test of the curvature-matched probe step.** I4 left the probe step
  at 0.002. That idea stays where I2 left it (§4 item 17).
- **Not yet shown:**
  1. *Relative or just larger?* A fixed damping of ~9e-3 on N2-4.0 might do the same.
     The relative form only earns its place if one constant works across systems.
  2. *No harm elsewhere.* 2.4e-6 was set from one N2-eq checkpoint at 10k; gram_max
     moves during training, so N2-eq, CO, C2 and the atoms can get a damping above
     1e-3 at other epochs. Untested.
  3. *Other failing cells.* N2 at 3.6 Bohr (5/5 diverged), N2 3.2 (1/5), CO 4.0 (1/5).
  4. *Mechanism.* The per-epoch gram_max / damping_eff / gram_top_weight traces of
     arm and control are in the offline wandb runs, unread: what damping the arm
     actually ran at, and whether the control's Gram changes before its event.
- **I5 (written 2026-12-17, not run): the same setting on the rest of the results
  table.** Decision (user): rerun the AdaSPRING column with Gram-tied damping on C, N,
  O, H4 (square), N2-eq and CO; N2-4.0 is I4. `slurm/i5_table_gram_damping_100k.sbatch`,
  26 tasks, ~235 GPU-h: carbon, N, O, H4 × seeds 0–4 (eta 0.02) and N2-eq, CO × seeds
  0–2 (eta 0.002).
  - Each task copies the batch file behind the present table cell — D7 `ssu_defaults`
    for carbon and H4, D9 for N and O, D10 for N2-eq and CO — and its seed. Checked by
    diffing the trainer flags task by task: the only difference is
    `relative_damping=2.4e-6`.
  - **Reading, fixed before the run:** no harm = each system's eval energy within seed
    noise of its existing cell and nothing diverges (none of the six diverged before,
    so any divergence is a regression). Clearly worse on a system = the constant does
    not transfer; read that system's `damping_eff` trace first.
  - This is open point 2 above (no harm elsewhere). Registered as I5 in
    `divergence_check.py` and `parse_eval_energies.py`.
  - Seed counts in the table would then be 5 (atoms, H4), 3 (N2-eq, CO) and 8
    (N2-4.0); I4 seeds 0–2 match E14's three if a uniform count is wanted.
- **Still proposed, not written (I6):** relative damping on N2 3.6 (5 seeds) and one
  ablation arm on N2-4.0 with a fixed damping of 9e-3 (3 seeds) — open points 1 and 3.

**PARKED 2026-12-16 (revisit if I4 is ambiguous or fails):**
1. **I3, Gram scale across the stretch scans** — `slurm/i3_gram_scale.sbatch`, written
   and dry-run, ~1 GPU-h. Says whether the Gram scale tracks the divergence pattern
   (kill: C2 4.66 or CO 4.31 as high as N2-4.0) and whether the top eigenvalue sits on
   a few walkers or is collective.
2. **I1, ĥ on the 14-electron cells** — READ 2026-12-17 (job 43381302), see I1
   RESULT: dead as a cause. Threshold from I2: the energy-scale idea needs ĥ·cap ≈ 60–200 Ha.
   `python slurm/i1_energy_scale.py --summary .../phase_i/i1_energy_scale`.
3. **L-in-the-probe frozen test** — not written. φ' = β(I−P_S)φ + J_S⁺[L J e]_S,
   e' = e − ηφ' on a frozen checkpoint; success = grows on N2-4.0 at the run's β,
   contracts at 0.99 and on N2-eq/CO. ~10–15 GPU-h. My estimate was ~1 in 4.
4. **Per-walker Jacobian row clipping** (Phase F lever F5, never run) — the
   alternative fix if I4's `gram_top_weight` / `gram_row_ratio` traces show the top
   eigenvalue carried by a few walkers.
5. **Node of I2 task 0** — `sacct -j <jobid> --format=JobID,NodeList`, to see whether
   the doubled float32 floor on that task was a hardware effect.

**Next action:** `sbatch slurm/i5_table_gram_damping_100k.sbatch`; read the Gram
traces of I4's arm and control from wandb.

### Phase D — superseded header (the plan, as written before the runs)

**Why.** Both comparison papers report at 100k. E10 was visibly unconverged at 50k
(every arm still improving 0.1-1.0 mHa per 5k, no arm reaching chemical accuracy on
either molecule), so its result is a fixed-budget comparison and PRIME-SR's ~2.9 mHa
deficit would partially close given longer. 100k puts the whole results section on one
protocol that matches both papers and removes that caveat -- or forces it to be
restated honestly.

**What did NOT change, contrary to the review feedback that prompted this.** The
decaying learning rate and the norm constraint were already on. All 337 real runs in
Phases A-C used `inverse_time` with `learning_decay_rate=1e-4`, no exceptions; 303 of
337 used `constrain_norm=true, norm_constraint=1e-3`, and the only 34 that did not are
E2's constraint-off arm (15) and all of E4 (18), which were the stress tests that
established why it is on elsewhere -- 10 of 15 constraint-off runs diverged inside ~160
epochs. Phase D now passes all four settings explicitly on the command line so they
appear in the `.out` config dump instead of resting on defaults.

**What DID change:** `nepochs` 50000 -> 100000 (the presets already said 100000; the
Phase B/C scripts were overriding them *down*), and a **mu=0.999 arm** on D9/D10/D11.

**Why mu=0.999.** "Tuned SPRING" meant best-of-{0.95, 0.99, 0.995}, and on four of the
seven conditions the winner was the TOP of that grid with the trend still going: N
(0.268 -> 0.214 -> 0.197), N2 (14.900 -> 11.818 -> 11.668), CO (12.872 -> 9.607 ->
9.210) and carbon at eta=0.005 (0.201 -> 0.162). That baseline is censored, not tuned,
and claim A rests on it. A stronger fixed mu can only narrow or flip our claim-A ties --
which is the reason to run it, not to skip it. Claim B is untouched either way:
PRIME-SR settles near 0.953 regardless. O and carbon at eta=0.02/0.05 have interior
optima and need no new arm. Watch for instability: eta/(1-mu) jumps 5x at 0.999.

| # | script | array | runs | ancestor | note |
|---|---|---|---|---|---|
| **D7** | `d7_headtohead_seeds_100k.sbatch` | `0-39` | 40 | E7 | arms unchanged |
| **D9** | `d9_atoms_headtohead_100k.sbatch` | `0-59` | 60 | E9 | +mu=0.999 (arm 5) |
| **D11** | `d11_eta_robustness_carbon_100k.sbatch` | `0-29` | 30 | E11 | +mu=0.999 (arm 4) |
| **D10** | `d10_molecules_hometurf_100k.sbatch` | `0-41` | 42 | E10 | +mu=0.999 (arm 6) |

**Every new arm is APPENDED, never inserted**, so D-index *i* means what E-index *i*
meant and the two protocols compare cell by cell. Verified by simulating all 212 index
mappings against the sbatch arithmetic.

**The job names start `d`, not `e`, and this is load-bearing.**
`parse_eval_energies.py` globs on job name, so a job called `e9-atoms-100k` would match
`slurm-e9-atoms-*` and be silently averaged into the 50k results. Do not rename them.

**Parser support is in place.** `parse_eval_energies.py` now registers D7/D9/D10/D11 —
plus **E7, which was never registered**, because H4 has no literature reference and the
mHa-above-reference path did not apply to half its cells; `reference_for()` now returns
None there and both the report and the backfill fall back to raw Ha. Each experiment
carries its own wandb project, so `--experiment E10 D10` parses both and backfills each
to the right place. Phase D runs land in **`vmcnet-phase-d`**.

**Still not fixed:** `preset_configs/{N2_eq,CO}.json` say `eval.nchains=2000` against
`vmc.nchains=1000`. D10 overrides it, as E10 did, but the presets remain a trap for any
new script.

## 6. Protocol (hold these fixed)

- **Random init throughout**, no KFAC preliminary phase. Matches PRIME-SR's electronic
  protocol, and is *required* because reload restores the RNG key (see §7).
- float32, exactly 1 GPU per run (spectral indicators and the probe are per-device-batch
  quantities), eta=0.02 unless stated, `check_for_nans=True` on sweeps.
- **Always use `energy_noclip`.** The clipped energy drives the gradient but is biased,
  and the bias depends on walker count — it corrupts any cross-nchains comparison.
- **Score with mean ± s.e.m. across seeds, worst seed, and spread.** Not mean alone:
  E6 showed the effect can live entirely in seed sensitivity.
- Final energies come from the **eval phase**, not a training tail.
- Carbon reference −37.8450 Ha (Chakravorty 1993). **H4 has no literature benchmark** —
  the in-repo −2.0301 is our own FCI/cc-pVTZ estimate and VMC goes *below* it, so quote
  H4 as raw energies and compare arms to each other only.

## 7. Operational gotchas (each of these cost real time)

**vmcnet**
- `reload` restores `data`, `params` *and the RNG key*, so `--config.initial_seed` has
  no effect and `nchains` silently cannot change under a reloaded checkpoint. Hence
  random init everywhere.
- `H4.json` originally inherited `nepochs=200000`; all presets now set vmc/eval blocks
  explicitly.
- `check_for_nans` defaults to **False**, and `nan_safe` masks NaNs — a diverged run
  otherwise burns its whole allocation.

**wandb**
- The `ml_collections` ConfigDict is logged as **one YAML string**, so no sweep
  parameter is queryable. Backfill `x_*` config fields (skill script does this).
- The built-in summary holds **only the last step** — too noisy to rank runs. Backfill
  tail averages.
- **The eval phase restarts its step counter, so wandb DROPS it entirely.** Eval
  energies — the publishable numbers — must be parsed from the slurm `.out` files
  (eval lines lack the noclip parenthetical) and backfilled as `x_eval_energy`.
  Always pull `.out` files locally alongside syncing.
- `sync_wandb.sh`: run **unfiltered** on a login node. The name filter once matched
  only `wandb-metadata.json`, which is often absent, and silently synced 1 of 24 runs
  while looking successful. Fixed to fail open, but unfiltered is still safer.

**`wandb sync` beta path is broken on the Savio login nodes — use `--legacy`** (found
2026-09-13). A bare `wandb sync` prints "Using wandb beta sync" and then dies with
`ServicePollForTokenError: Failed to read port info after 30.0 seconds (wandb-core
PID=...)`. The helper process never comes up. `wandb sync --legacy "$d"` works every
time. Symptom to recognise: the run directory is fine and the run itself completed
normally — only the uploader fails. Also note `wandb` is **not on `PATH`** outside
`sync_wandb.sh`; prepend
`export PATH="/global/scratch/users/$USER/envs/vmcnet/bin:$PATH"` before any manual
`wandb` invocation or you get a bare `command not found` that looks like a broken env.

**A `.synced`-less directory tree makes a "sync Phase E" command re-upload the entire
campaign** (found 2026-09-13, cost several hours and wiped Phase C's backfill). The
older runs had no `.synced` markers, so a naive loop over `offline-run-*` walked from
July 30 forward, re-uploading ~500 runs that were already in wandb — and because a
re-sync reverts server-side state (below), it destroyed the backfilled `x_eval_*`
summary fields on Phases A-C *and* undid the `*_killed1200` renames on the two
superseded E10 cells, recreating a duplicate-name collision that then let the backfill
stamp a dead 1,200-epoch run with the good run's eval energy. Two defences: mark
everything already uploaded (`for d in .../offline-run-2026{0730,08}*; do touch
"$d/.synced"; done`), and **scope any manual sync loop to the date range you actually
mean**. Verify afterwards with a duplicate-name check, not just a run count.

**`wandb sync` REVERTS server-side edits — re-run the backfill after every sync.** Syncing
an offline run directory restores that run's *local* state, wiping anything changed
through the API: run name, notes, and **all backfilled `x_*` summary fields**. Observed
2026-08-15, when re-syncing two E10 runs undid both a rename and a field cleanup. Config
`x_*` survived; summary `x_*` did not. Consequences:

- After any `bash slurm/sync_wandb.sh`, re-run
  `python slurm/parse_eval_energies.py --experiment ... --backfill`. It is idempotent, so
  this is free insurance.
- Renaming a superseded run to free its cell name is not durable — a later sync brings the
  duplicate back. Either delete the stale offline run dir under
  `/global/scratch/users/$USER/wandb/wandb/` so it cannot be re-synced, or accept that the
  rename may need repeating.
- Verify writes with a **fresh** `wandb.Api()`. The client caches `api.runs()` within an
  instance, so a rename verified through the same object reads back stale and looks like
  it failed when it did not.

**Reports** — see the `wandb-experiment-report` skill (`~/.claude/skills/`), which
encodes these and ships a verifier. Two that bite hardest: `Runset` filters must use
`Config('k') == v` (the `config.k == v` form parses to an *empty* filter and silently
shows every run in the project), and `Report.from_url` never returns the real width, so
every load-edit-save clobbers `fluid` back to `readable` unless you re-set it.

Two more found while writing the E9/E11 reports:

- **Never put `/` in a report title.** The slug is built from the title, so a title like
  "29/50 runs" adds a path segment and `Report.from_url` dies with
  `ValueError: too many values to unpack (expected 5)` — the report becomes uneditable
  through the API. Write "29 of 50". (Both Phase C reports hit this and were renamed.)
- **To edit a report in place, set `report.id`** to the trailing base64 of its URL before
  `save()`. A bare `wr.Report(...)` + `save()` always mints a *new* report, so a
  re-run of a report script silently creates duplicates rather than updating.
- The verifier flags any runset matching 0 runs, because that is normally the empty-filter
  bug. When a cell is genuinely empty — E9 has no PRIME-SR runs on O — that FAIL is
  expected; confirm the same filter pattern returns runs elsewhere, keep the runset so
  the absence is visible, and say so in the report text. Do not delete the runset to
  make the verifier quiet.

**Found during the stretched-N2 follow-up (2026-09-15 to 09-25):**

- **The optimizer diagnostics are in wandb, not only on Savio.** `mu`, `r_hat`,
  `probe_r_ip`, `probe_res_norm`, `norm_cap_applied` and `update_sq_norm_preclip` are all in
  run history via `scan_history` (sampled every 10 steps). This log once said they had to
  be pulled from the logdirs; that was wrong.
- **`norm_cap_applied` is hard-wired to 0.0 when `constrain_norm=False`**
  (`get_update_norm_diagnostics`), and under a different C it measures against that C. To
  compare across constraint settings, compute the fraction of steps with
  `update_sq_norm_preclip > 1e-3` yourself.
- **`parse_eval_energies.py` prints "N cell(s) need a real rerun — resubmit exactly these"
  for diverged cells.** For a stability experiment that advice is wrong: divergence is the
  result. `divergence_check.py` is the authority on whether and when a run diverged.
- **Registering a new experiment touches five places:** in `parse_eval_energies.py` the
  `_eNN_cell` function, the `EXPERIMENTS` entry, the `SCRIPTS` entry and — for any new arm
  name — `METHOD`; plus the `EXPERIMENTS` entry in `divergence_check.py`. A missing
  `SCRIPTS` entry crashes `report()`; a missing `METHOD` entry crashes the backfill.
  `x_adaptive` used to be a hard-coded tuple of arm names and would silently have written
  `False` on E19's SS-SPRING arms; it is now derived from `METHOD`.
- **Run the analysis scripts with the `vmcnet-py312` interpreter.** The conda `(base)`
  Python has no `wandb`, so `--backfill` dies with `ModuleNotFoundError` *after* printing a
  perfectly good summary.
- **`sacct` shows only today's jobs by default** — pass `-S now-7days` (and `-X` to
  collapse job steps), or a job submitted days ago looks like it never ran.
- **Test sbatch index arithmetic under bash, not zsh.** zsh arrays are 1-indexed and bash's
  are 0-indexed, so checking `${ETAS[$i]}` in an interactive zsh gives wrong answers. Use
  `bash -c '...'`.
- **The n0135 exclusion is baked into E15-E19** as `#SBATCH --exclude=n0135.savio3`; every
  older script still relies on its submit-command comment. A command-line `--exclude`
  *replaces* the directive rather than merging with it.

## 8. Code and assets added during the campaign

- **Diagnostics** in all three optimizers: `update_sq_norm_preclip`,
  `norm_cap_applied`; SS-SPRING adds `probe_res_norm`, `probe_r_ip` (new `r_ip` state);
  PRIME-SR gains a `mu_cap` ablation knob (default 1.0 = no-op).
- **SPRING momentum schedule**: `mu_init`, `mu_warmup_steps`, `mu_ramp_steps` (defaults
  are a no-op — constant-mu SPRING is bit-identical). SPRING now logs `mu` too, so all
  three methods overlay on one momentum axis. Tests in
  `tests/units/updates/test_spring_mu_schedule.py`.
- **Presets**: `H4.json` (fixed), `N2_eq.json`, `N2_4.0.json`, `N.json`, `O.json`,
  `CO.json`, `reference_energies.json`.
- **Runbooks**: `docs/PHASE_A.md`, `docs/PHASE_B.md`, `docs/PHASE_C.md`, this log.
- **Paper draft**: `docs/results_section.md` — the results section, every number
  recomputed from the .out files / wandb at draft time rather than transcribed.
- **Skill**: `wandb-experiment-report` — builds these reports and verifies them.
- **`slurm/divergence_check.py`** — when and how each run died, read from the `.out` files
  (wandb downsamples and drops the terminal NaN row). The authority for stability
  experiments; `parse_eval_energies.py` answers the different question of what energy a
  run reached.
- **Stretched-N2 follow-up scripts**: `slurm/e15_n2_stretched_seedcheck.sbatch`,
  `e16_n2_stretched_spring_mu0995.sbatch`, `e17_n2_stretched_eta_sweep.sbatch`,
  `e18_n2_stretched_eta0015.sbatch`, `e19_n2_stretched_normcap.sbatch`. Each header records
  the prediction as it stood *before* the run.
- **`slurm/n2_failure_anatomy.py`** (2026-10-01). Reports *how* the N2-4.0 runs failed;
  `divergence_check.py` reports *when*. It covers:
  - first-catastrophe detection;
  - SPRING's exact-arithmetic bound on the momentum buffer;
  - trigger calibration;
  - the local-energy-spike response.

  It reads wandb history by default, or per-epoch logdir `.txt` files with `--logdirs`
  (Phase F step F1). The wandb mode has been run. The `--logdirs` mode has only been
  checked on a synthetic logdir.
- **Phase F F2/F3 (2026-10-01):**
  - `diagnostics` and `safeguard` options in
    `vmcnet/updates/same_sampled_spring_unified.py`, both default off. Their keys are in
    `default_config.py`, and the tests are in
    `tests/units/updates/test_same_sampled_spring_unified.py`.
  - `slurm/f2_n2_replay.sbatch` is the checkpoint replay of E14 s1 and E18 s2.
  - `slurm/f2_replay_summary.py` is its readout.
- **Phase F F3b (2026-10-04):**
  - `carried_cap` option, default 0 = off.
  - `slurm/f3b_n2_carried_cap.sbatch`: six failing states × {no cap, cap 10}.
  - `f2_replay_summary.py` gained the `--precursors`, `--carried` and `--pattern`
    options.
- **Phase F F3c (2026-10-07):**
  - `safeguard_carried_window/_count/_k`: the carried trigger, which rewinds at once.
    Window 0 = off.
  - With `safeguard` on, a non-finite probe rewinds and cannot NaN β.
  - `slurm/f3c_n2_cap_rewind.sbatch`: six failing states × {rewind, rewind + cap 10}.
  - `f2_replay_summary.py --sustained` calibrates W/M; the onset table now shows `mu`.
- **Phase F F4d (2026-10-07):**
  - `vmcnet/updates/sr_kernel.py` (`get_sr_kernel_fn`): the centre-first Gram.
  - `gram_center_first` key in all four SR optimizer blocks, default off.
  - `slurm/f4_one_step_check.py`: one-step float32 diagnosis from a checkpoint.
  - `slurm/f4d_n2_center_first.sbatch`: six failing states with the fix only.
- **Phase G (2026-10-16):**
  - **Every Phase F code item above is REMOVED from master** (e3a68e7): `vmcnet/` and
    `tests/` are identical to d9605b5 (E14's commit) again, tagged `ss-spring-original`.
    The F2-F6 sbatch files and `f4_one_step_check.py` need those keys; run them from
    7a6116b if ever needed.
  - Presets `N2_{2.4,2.8,3.2,3.6}`, `C2`, `CO_4.0`, `H10_{1.8,3.6}`, `H4_1.0`, and the
    H4_1.0 FCI/CBS reference (−1.4390) in `reference_energies.json`.
  - `slurm/g1_n2_bond_scan.sbatch`, `g2_heavy_strong_correlation.sbatch`,
    `g3_hydrogen_strong_correlation.sbatch`. Each refuses to run unless `vmcnet/*.py`
    matches the tag. Submit from master after `git fetch --tags`, never from the tag.
  - G1-G3 registered in `parse_eval_energies.py` and `divergence_check.py`.
  - `slurm/report_g_strong_correlation.py`: the Phase G wandb report.
  - Gotcha: `slurm/sync_wandb.sh` still calls `wandb sync` without `--legacy`, which
    fails on Savio login nodes. Phase G was synced with a manual loop scoped by
    project name (`grep -qas vmcnet-phase-g` over each offline run dir) under `nohup`.
    `find -newermt <date>` tests the run directory's last-modified time, which was
    before the sync date (a filter on the sync date matched 0 of 72), so use the
    submission date or earlier.
- **Phase I (2026-12-06):** `vmcnet/updates/energy_scale.py` and its unit tests;
  `slurm/i1_energy_scale.py` / `.sbatch`; `slurm/i2_probe_step_calibration.sbatch`;
  `h1_frozen_probe.py --probe-lr-mult` (default 1 = unchanged; its summary now prints
  the probe step); `slurm/i3_gram_scale.py` / `.sbatch` and
  `slurm/i4_n2_gram_damping_100k.sbatch` (2026-12-16) and
  `slurm/i5_table_gram_damping_100k.sbatch` (2026-12-17); I4 and I5 are in
  `divergence_check.py` and `parse_eval_energies.py`. Both sbatch files were dry-run for every array index under their
  own shell options with `python` stubbed.
- **Phase G follow-up, G4/G5 (2026-10-31):**
  - Presets `C2_{3.26,3.73,4.19,4.66}` and `CO_{3.02,3.45,3.88,4.31}`: 1.39/1.59/1.79/
    1.98x each molecule's preset equilibrium, matching N2 at 2.8/3.2/3.6/4.0 Bohr.
  - `slurm/g4_c2_stretch_scan.sbatch` (32 runs), `slurm/g5_co_stretch_scan.sbatch`
    (37: the two arms plus SS-SPRING seeds 5-9 at CO 4.0, `G_EXTRA` in the parsers).
  - Gotcha, cost one resubmission: an index-decoding check run without `set -u`
    passes a script that dies under it (unset `SYS_I` silently became index 0). Test
    sbatch scripts by running them end to end under their own shell options, with
    `python`/`vmc-molecule` stubbed; that check is how the G5 fix was verified.

## 9. How to keep this document current

Update it in the same pass as the wandb report for a finished experiment — while the
reasoning is still loaded. Deferring is how it rots. Per experiment, touch:

- **§3** if the headline result moved; **§5** always (one row: what ran, what it found,
  report link); **§10** so the document still ends with an executable next action.
- **§4** whenever a hypothesis dies — the highest-value section here, because it is
  what stops a future session re-proposing an idea that already cost GPU-hours. Record
  the number that killed it, not just the verdict.
- **§7** for any operational gotcha that cost real time. Those are invisible in the
  code and brutal to rediscover.

Two rules. Write contradicting results in the same plain voice as supporting ones — a
log that reads as advocacy is useless for planning. And when a later experiment
overturns an earlier conclusion, **correct the earlier entry in place**, don't only
append: a reader who stops halfway must not walk away believing something already
disproved. (E0's row and §4 item 5 are the worked example.)

Ideas rejected *without* running anything belong in §4 too, marked as reasoned rather
than measured — they are just as expensive to rediscover.

## 10. If you are picking this up cold

1. Read §3 (the qualified headline) and §4 (ideas already ruled out). **Claim B held on
   six systems and three learning rates and has one counterexample on the seventh:
   SS-SPRING diverges on N2 at 4.0 Bohr on 6/8 seeds (§4 item 9, §5 Phase E).** It is a
   high-momentum instability — fixed SPRING at mu=0.995 also diverges there — not an
   SS-SPRING defect. Claim A still does not generalise (oxygen). Lead with Claim B *scoped
   to stability*, and never write "never lost" again. **Phase G (2026-10-29) widened
   the counterexample's scope precisely:** SS-SPRING also diverges on N2 at 3.2 and 3.6
   Bohr and on CO at 4.0 Bohr, and is clean on C2, stretched H10 and both H4 squares —
   so the exception is not "strongly correlated systems" (§4 item 16, §5 Phase G).
   **G4/G5 (2026-11-13) narrowed it further:** at matched stretch ratios C2 never
   diverges and CO only rarely (3/25), so the exception is **stretched N2**, with
   occasional failures on CO at 1.84-1.98x. Do not write "stretched dimers" or
   "stretched heavy-atom multiple bonds".
2. **All planned compute is done.** Phases A-E: 617 runs, plus 23 in the E15-E19
   stretched-N2 follow-up. Phase D is 169/172 (the 3 misses are the appended mu=0.999
   molecular arm, which diverged at eta/(1-mu)=2); Phase E's misses and every E15-E19
   divergence are results, not gaps. **Do not resubmit diverged cells** — they are
   deterministic given the seed.
3. **The stretched-N2 divergence is diagnosed (§4 items 9-15).** The realized step is too
   large on this geometry and the norm constraint postpones divergence while it binds.
   Both obvious fixes are closed: a lower eta is too inaccurate, a looser cap diverges
   sooner. **The way forward is §5 Phase F (written 2026-10-01, nothing run):**
   - **F1 done 2026-10-01: the bound check failed its sanity test (see Phase F, F1 RESULT). F1b done too (bound = clean detector at ratio>3, not a precursor). F2/F3 are implemented (flags `diagnostics`, `safeguard`, default off). F2/F3 replays ran (safeguard-on survived both, see F2/F3 RESULT). Precursors read: carried momentum ||A(beta phi)||/||eps|| is the precursor; K calibrated at 10; F3b carried-momentum cap implemented (`carried_cap`) and run 2026-10-07: it does NOT prevent the catastrophe (capped 4/5 fail vs baseline 5/6); it slows the approach and the run then dies via the uncapped probe (see Phase F, F3b RESULT). F3c (rewind when the cap keeps binding + probe guard) implemented 2026-10-07, ON HOLD. Root cause found 2026-10-07: the Gram is centred after the uncentered NTK (float32 cancellation, ~77% step error on E15 s6); F4d `gram_center_first` implemented in all four SR optimizers. F4d one-step check done (step error 83% -> 11%) and F4d replay run 2026-10-08: 6/6 still fail; numerics fixed (bound ratio < 1 through every approach) but the probe diverges before every event while beta is frozen at ~0.997 (see Phase F, F4d RESULT). Step 0 done 2026-10-08 (r_ip alarm dead: it fires routinely on stable systems). F5 run 2026-10-08/09: the beta* guard survives 6/6 N2 replays (F4d 6/6 failed) but binds on ~100% of rows on every system, cutting momentum to ~0.2-0.6 (see Phase F, F5 RESULT). Route chosen 2026-10-09: adopt F5 as a method. F6 run and read 2026-10-12: 0/34 diverge but the method is 3-8x less accurate on every system (stretched N2 eval 291 mHa); F5 method REJECTED (Phase F, F6 RESULT). Next action: user to choose between a noise-corrected guard, F3c rewind with F4d, or the fixed-momentum control; read per-seed F6 N2-4.0 eval vs training tail first. Superseded next action: `sbatch slurm/f6_guard_scratch_100k.sbatch`. Superseded next action: read the same-epoch energies, then choose between the attribution control, adopting F5, or a noise-corrected guard. Superseded next action: `sbatch slurm/f5_beta_star_guard.sbatch`, readout `f2_replay_summary.py --carried --guard --pattern "f5_*"`. Superseded next action: beta-ceiling replay (F4d on, beta <= 0.99, needs a new key), then a controller stability channel or F3c with F4d on. Superseded next action: rerun `f4_one_step_check.py` to confirm the F4d rows match f64, then `sbatch slurm/f4d_n2_center_first.sbatch`. Superseded next action: read the E15 s6 cap-arm .out (`_9`), run `f2_replay_summary.py --sustained` on the F3b and F2 logroots to pick W/M, then `sbatch --export=ALL,SG_W=..,SG_M=.. slurm/f3c_n2_cap_rewind.sbatch` (Phase F, F3c IMPLEMENTED).** Original F1 command:
     `python slurm/n2_failure_anatomy.py --logdirs "/global/scratch/users/$USER/vmcnet_logs/phase_e/e1[4-9]*/*N2_4.0*"`
     (zero GPU). It checks SPRING's exact bound at every epoch. Its answer decides
     whether F2's numerical guard alone can prevent the first catastrophe, or only rescue
     runs after it. Also confirm the E14 s1 and E18 s2 10k checkpoints exist.
   - **Then F2:** add the instrumentation and the exact-bound guard (flag, off by
     default), and replay E14 s1 and E18 s2 from 10k, guard off and on (~2–3 GPU-h).
   - **Then F3–F7 as F2 directs.** These are rewind-and-reset, a controller stability
     channel, damping coupled to β, per-walker Jacobian clipping, log-rescaled inputs,
     inter-atom MCMC moves, and the init factorial.
   - The earlier options stand as ablations, not the method:
     - Cap β at 0.99. It tunes the knob Claim A leaves untuned.
     - Scale `norm_constraint` with the schedule.
   - **Phase I is the current open thread** (§5 Phase I). I2 read 2026-12-16: the
     probe-step fix is dead with the present controller (§4 item 17). New lead from
     the same runs: stretched N2's Gram is ~8× larger than N2-eq's or CO's at 10k.
     **I4 (2026-12-17): damping tied to the Gram scale gives 0/8 divergences on
     N2-4.0, against 2/2 for the same-week control and 6/8 before.** Next action: read
     I4's eval energies, then test it on the other cells (I5). I3, I1 and the
     L-in-the-probe test are parked (Phase I, "PARKED").
   - **Or report it as it stands**: "at momentum ≳0.995 the realized step is too large on
     stretched N2; the trust region delays divergence but does not prevent it." That is
     honest and complete without further compute.
4. **The paper's spine, in the order the evidence supports:** (a) Claim B — SS-SPRING is
   at least as good as PRIME-SR on six systems and three learning rates **wherever it is
   stable**, beating it by ~2.5 mHa on PRIME-SR's *own* N2-eq and CO at their *own*
   settings — **and it is not stable on the seventh, N2 at 4.0 Bohr, where it diverges on
   6/8 seeds (as does fixed SPRING at mu=0.995 on 2/3) while SPRING(0.99) and PRIME-SR
   complete.** The stability exception must travel with the claim in the abstract, not be
   deferred to a limitations paragraph.
   (b) The mechanism — PRIME-SR's momentum is blind to eta, settles at ~0.953, and that
   costs it a ~10× smaller effective step wherever the norm cap is not binding (§4 item
   8; r = −0.89 to −0.92 between log₁₀(eta/(1−mu)) and final error). (c) Claim A, scoped
   honestly: parity without tuning on carbon, H4, N, CO and N2-eq; loses on O and on
   carbon at eta=0.05.
5. **Fix `preset_configs/{N2_eq,N2_4.0,CO}.json`** — all three still set
   `eval.nchains=2000` against `vmc.nchains=1000`, which OOM'd E10's entire eval phase.
   D10, E13 and E14 all override it, but any new script using those presets hits it
   again. (N2_4.0 was added to this list in Phase E — same 14 electrons as CO.)
6. ~~Optional: add mu = 0.999 to E9's grid.~~ **Done in Phase D** (appended as arm 5 to
   D9/D10/D11). On N it is *worse* than 0.995 (0.204 ± 0.032 vs 0.157 ± 0.001), so the
   grid-edge worry was unfounded — the optimum is interior after all, and N's tuned
   baseline was not understated. On the molecules at eta=0.002 it diverged on 3 of 6
   cells (`eta/(1-mu) = 2`).
7. **Do not** re-propose: the small-N hypothesis, the warm-up mechanism, the
   matched-constant explanation, an eta sweep *as a step-size study on short runs*, beta
   locking at 1, the accumulated step as a stability predictor, the constrain_norm/phi
   mismatch, lowering eta as the stretched-N2 fix, cap fraction as a clean threshold, or
   strong static correlation as the cause of the divergence.
   All settled — see §4.
8. **Do not** overstate Claim A. It fails on oxygen (0/5 seeds) and carbon at eta=0.05
   (0/3). But do not swing too far the other way either: across all seven conditions
   SS-SPRING has the LOWEST mean (0.036 mHa) and worst-case (0.178) regret of any arm, and
   matches oracle per-condition tuning to −0.009 mHa on average. State Claim A as a
   regret result, not as per-condition parity.
9. **Quote D10, not E10, for the molecules.** The 50k non-convergence caveat is retired
   — D10 doubles the budget, absolute errors fall ~0.8 mHa, and arm ordering is
   unchanged. What still holds: the sub-0.5 mHa Claim A margins there remain the order
   of the per-run MC error, so quote the seed sweeps alongside any σ. Molecular eval
   uses **1000 inference walkers, not the papers' 2000** (memory limit at 14 electrons);
   the estimator is unbiased either way, the error bar is √2 wider, and the measured
   blocked MC error is ~0.19 mHa against ~0.035 on the atoms. Footnote it.
10. **Never compare arms at small eta without a high-momentum fixed baseline.** E10's
   original grid (mu ≤ 0.95) would have produced a 3.5 mHa "win" that was pure
   `eta/(1−mu)` artifact. §4 item 8 is the general statement of this trap.
11. **Always pull the `.out` files and check the eval phase actually ran**, and **re-run
    the backfill after every sync** (§7). wandb drops eval entirely and a sync reverts
    server-side edits, so both failures are invisible in the wandb UI.
