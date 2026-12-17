#!/usr/bin/env python3
"""F6 report: the beta* guard method run from scratch at 100k on every system, against
PRIME-SR, SPRING and the old SS-SPRING. Same sections as the F5 report
(slurm/report_f5_guard.py), plus an eval-energy section first, since F6 has full runs
with an eval phase.

Needs the F6 runs synced (`wandb sync --legacy`) and backfilled first, on Savio where
the .out files are:
    python slurm/parse_eval_energies.py --experiment F6 --backfill
Run:  python slurm/report_f6_guard.py            (creates the report, prints its URL)
      python slurm/report_f6_guard.py --url URL  (rebuilds that report in place)
Then: python ~/.claude/skills/wandb-experiment-report/scripts/verify_report.py <url>
"""

import argparse

import wandb_workspaces.reports.v2 as wr

from report_f5_guard import ENTITY, FULL, PD, PE, PF, grid, rs

HOST = PE  # next to the F5 and E14-E19 reports
F5_REPORT = (
    "https://wandb.ai/ren27-university-of-california-berkeley/vmcnet-phase-e/reports/"
    "F5-beta*-guard-vs-PRIME-SR,-SPRING-and-SS-SPRING-—-all-molecules--VmlldzoxODA4NTEzMQ=="
)
LEG = ["config:x_experiment", "config:x_arm", "config:x_seed"]

# molecule -> (section title, comparison project, source experiment, plain-SPRING arm,
#              energy range full, late-training zoom window, energy range in the zoom)
# Zoom ranges widened from the F5 report to hold F6's (worse) late-training energies.
SYSTEMS = {
    "N2_4.0": ("N2 at 4.0 Bohr (stretched) — the failing case", PE, None,
               "spring_mu0.99", (-112.0, -94.0), (10000.0, 100000.0), (-109.25, -108.9)),
    "N2_eq": ("N2 at equilibrium", PD, "D10", "spring_mu0.99",
              (-109.6, -109.0), (50000.0, 100000.0), (-109.57, -109.47)),
    "CO": ("CO", PD, "D10", "spring_mu0.99",
           (-113.37, -112.8), (50000.0, 100000.0), (-113.36, -113.27)),
    "carbon": ("carbon atom", PD, "D7", "spring_default",
               (-37.87, -37.6), (50000.0, 100000.0), (-37.852, -37.836)),
    "N": ("N atom", PD, "D9", "spring_mu0.99",
          (-54.62, -54.3), (50000.0, 100000.0), (-54.597, -54.580)),
    "O": ("O atom", PD, "D9", "spring_mu0.99",
          (-75.10, -74.8), (50000.0, 100000.0), (-75.082, -75.050)),
    "H4": ("H4", PD, "D7", "spring_default",
           (-2.037, -2.02), (50000.0, 100000.0), (-2.0352, -2.0325)),
}


def runsets(sysname, ss_only=False):
    """F6 first, then the old SS-SPRING; PRIME-SR and SPRING unless ss_only."""
    _, proj, exp, spring, *_ = SYSTEMS[sysname]
    sy = f"Config('x_system') == '{sysname}'"
    out = [rs(PF, "SS-SPRING + beta* guard (F6, from scratch)",
              f"Config('x_experiment') == 'F6' and {sy}")]
    if sysname == "N2_4.0":
        ss = f"{sy} and Config('x_arm') == 'ssu_defaults'"
        out += [rs(PE, "SS-SPRING (E14, s0-2)", f"{ss} and Config('x_experiment') == 'E14'"),
                rs(PE, "SS-SPRING (E15, s3-7)", f"{ss} and Config('x_experiment') == 'E15'")]
        if not ss_only:
            out += [rs(PE, "SPRING mu=0.99 (E14)",
                       f"{sy} and Config('x_arm') == 'spring_mu0.99'"),
                    rs(PE, "PRIME-SR (E14)", f"{sy} and Config('x_arm') == 'prime_sr'")]
        return out
    base = f"Config('x_experiment') == '{exp}' and {sy}"
    out.append(rs(proj, f"SS-SPRING ({exp})",
                  f"{base} and Config('x_arm') == 'ssu_defaults'"))
    if not ss_only:
        out += [rs(proj, f"SPRING mu=0.99 ({exp})",
                   f"{base} and Config('x_arm') == '{spring}'"),
                rs(proj, f"PRIME-SR ({exp})", f"{base} and Config('x_arm') == 'prime_sr'")]
    return out


def line(title, y, rx=FULL, ry=None, log=False):
    kw = {"range_y": ry} if ry is not None else {}
    return wr.LinePlot(x="Step", y=y if isinstance(y, list) else [y], title=title,
                       log_y=log, range_x=rx, legend_fields=LEG, legend_position="east",
                       **kw)


def zlabel(s):
    zoom = SYSTEMS[s][5]
    return zoom, f"{int(zoom[0] / 1000)}k-{int(zoom[1] / 1000)}k"


def bar(title, metric, xlab):
    return wr.BarPlot(metrics=[metric], title=title, orientation="h", groupby="x_arm",
                      groupby_aggfunc="mean", groupby_rangefunc="stderr", title_x=xlab)


def evals(s):
    if s == "H4":  # no literature benchmark: raw energies (campaign log section 6)
        err = bar("Eval energy by method [Ha], mean ± s.e.m. over seeds",
                  "x_eval_energy", "energy [Ha] (lower is better)")
    else:
        err = bar("Eval error by method [mHa above reference], mean ± s.e.m.",
                  "x_eval_mHa", "mHa above reference (lower is better)")
    note = " (diverged seeds have no eval: survivors only)" if s == "N2_4.0" else ""
    return grid([
        err,
        bar(f"Eval local-energy variance [Ha^2]{note}", "x_eval_variance",
            "variance [Ha^2] (lower is better)"),
    ], runsets(s))


def energy(s):
    _, _, _, _, full_e, _, zoom_e = SYSTEMS[s]
    zoom, z = zlabel(s)
    return grid([
        line("Energy over the full 100k", "energy_noclip", ry=full_e),
        line(f"Zoom: epochs {z} (late training)", "energy_noclip", rx=zoom, ry=zoom_e),
        line("Local-energy variance (log)", "variance_noclip", log=True),
        line("MCMC acceptance ratio", "accept_ratio"),
    ], runsets(s))


def momentum(s):
    zoom, z = zlabel(s)
    return grid([
        line("mu: SPRING fixed, PRIME-SR and SS-SPRING adaptive (F6: the controller's "
             "beta, NOT the applied momentum)", "mu", ry=(0.0, 1.05)),
        line(f"Zoom: epochs {z}", "mu", rx=zoom, ry=(0.9, 1.01)),
        line("F6 only: momentum actually applied, min(beta, 2 beta*)",
             "diag_beta_applied", ry=(-0.05, 1.05)),
        line("F6 only: beta* and cos(eps, A phi) (guard binds iff carried/eps > 2 cos)",
             ["diag_beta_star", "diag_momentum_cos"], ry=(-0.3, 1.0)),
    ], runsets(s))


def probe(s):
    return grid([
        line("beta (mu): old SS-SPRING seeds against F6", "mu", ry=(0.0, 1.05)),
        line("r_hat -- the probe ratio beta is derived from", "r_hat", ry=(0.0, 1.05)),
        line("probe_r_ip (clipped at 1 in r_hat; F6 sanitises non-finite values)",
             "probe_r_ip"),
        line("probe residual norm (log)", "probe_res_norm", log=True),
    ], runsets(s, ss_only=True))


def step(s):
    zoom, z = zlabel(s)
    return grid([
        line("Squared update norm before the cap (log)", "update_sq_norm_preclip",
             log=True),
        line("Norm cap binding (1 = rescaled this step)", "norm_cap_applied",
             ry=(-0.05, 1.05)),
        line(f"Zoom: epochs {z} (log)", "update_sq_norm_preclip", rx=zoom, log=True),
        line(f"Zoom: epochs {z}", "norm_cap_applied", rx=zoom, ry=(-0.05, 1.05)),
    ], runsets(s))


DESCRIPTION = f"""\
**Follows from F5** ([F5 report]({F5_REPORT}); docs/CAMPAIGN_LOG.md, Phase F). In F5,
the beta\\* guard stopped the stretched-N2 catastrophe in 6/6 checkpoint replays. The
F4d replays of the same states had failed 6/6. But the guard bound on ~100% of steps on
every system. It cut the applied momentum from beta ~0.997 to ~0.5 (N2-4.0, N2-eq, CO)
or ~0.2-0.3 (H4, N, O, carbon). That makes it a different method, and F5's 5k
late-training windows could not show what it costs in accuracy.

**What F6 is.** The F5 method run from step 0 at the full 100k protocol: SS-SPRING with
`beta_star_guard` (main-solve momentum min(beta, 2 beta\\*)) and `gram_center_first`
(F4d). The two flags are not separated. Everything else is identical to the original
cells it pairs with: preset, seed (so the same initial parameters), eta, schedule, norm
cap C = 1e-3, 100k epochs and the eval phase. `diagnostics` was on, which only adds
logging (one extra jvp per step), so wall time is not comparable.

**What ran: 34 runs, one arm.**

| system | seeds | eta | paired original cells |
|---|---|---|---|
| N2 at 4.0 Bohr | 0-7 | 0.002 | E14 (s0-2) + E15 (s3-7): old SS-SPRING diverged on 6/8 |
| N2-eq, CO | 0-2 each | 0.002 | D10 |
| carbon, H4 | 0-4 each | 0.02 | D7 |
| N, O | 0-4 each | 0.02 | D9 |

Every panel grid shows F6 against the old SS-SPRING (no guard, no F4d), PRIME-SR and
SPRING at mu = 0.99 (the published default; `spring_default` on D7) for the same system.

**What would confirm it (framed before the run).** Stretched N2: 0-1 of 8 seeds diverge,
with eval energies near the old survivors (12.3 mHa) and E14's SPRING (15.0) and
PRIME-SR (17.6). Stable systems: eval energies within the seed spread of the original
SS-SPRING cells.

**Scope.** Seed counts are 8 / 3 / 5, as in the originals. Eval energies are the
publishable numbers; wandb drops the eval phase, so they were parsed from the slurm .out
files and backfilled as summary fields (`x_eval_mHa`, `x_eval_variance`). Old
stretched-N2 SS-SPRING seeds that diverged have no eval, so that bar is the 2 survivors.
For F6, `mu` is the controller's beta, not the momentum applied; the applied momentum is
in Momentum panels 3-4.
"""

TAKEAWAYS = """\
- **F6 never diverges: 0/34 runs, including 0/8 on stretched N2** (old SS-SPRING 6/8).
  The stability half of the prediction holds.
- **But it is less accurate on every system, by many standard errors, so the method is
  rejected.** Eval error, mHa above reference:

  | system | F6 | old SS-SPRING | PRIME-SR | SPRING mu=0.99 |
  |---|---|---|---|---|
  | carbon | 1.131 ± 0.031 | 0.142 | 0.183 | 0.138 |
  | N | 1.255 ± 0.061 | 0.157 | 0.217 | 0.170 |
  | O | 3.133 ± 0.201 | 0.603 | 0.577 | 0.453 |
  | H4 (raw Ha) | -2.03327 | -2.03421 | -2.03410 | -2.03420 |
  | N2-eq | 34.65 ± 1.96 | 10.58 | 13.27 | 11.12 |
  | CO | 36.06 ± 1.38 | 8.33 | 11.22 | 8.84 |
  | N2-4.0 | 291 ± 113 (worst 954) | 12.27 (2 survivors) | 17.61 | 14.99 |

  That is 8x worse on carbon and N, 5x on O, +0.94 mHa on H4, and 3-4x (+24-28 mHa) on
  N2-eq and CO. F6 trails every arm, including SPRING at mu = 0.9 on N2-eq (17.9) and
  CO (16.3), and the mistuned mu = 0.8 arm on H4 (-2.03393).
- **The molecules get worse late in training, and no divergence check catches it.** The
  best 100-epoch block of training energy is close to the old arms. The final block
  matches the eval: N2-eq 11-15 -> 29-34 mHa, CO 14-16 -> 26-38, N2-4.0 20-84 -> 30-209.
  See the late-training zoom panels.
- **On the atoms, the training energy dips below the exact energy.** The best block is
  1.7-4.8 mHa below it on carbon, 2.3-4.9 on N and 3.2-8.3 on O; the final block is back
  above. Picking the best of ~1000 blocks explains well under 1 mHa of that, so the
  sampled energy is biased low for a while. A reading, not verified: with momentum ~0.2,
  each step fits the noise of its own walker batch.
- **Stretched N2: the eval finds a heavy tail that training never sampled.** The
  eval-minus-training-tail gap tracks the eval variance at r = 0.999 over the 8 seeds.
  - s0, s3, s4 and s7 have eval variance 9-53 Ha^2 and lose 82-854 mHa at eval.
  - The healthy scale is 0.19-0.26 Ha^2 (the old SS-SPRING survivors E15 s4/s5).
  - Even the four clean seeds (variance 2.6-4.7) sit at 51-84 mHa.
- **What this settles.** A guard that binds on every step is a different, worse
  optimizer: momentum ~0.2-0.6 buys stability at 3-8x the error on the stable systems.
  Stretched N2 still has no stable *and* accurate SS-SPRING variant. Still open: a guard
  that binds only when the momentum does harm, rewind (F3c) with F4d on, and the
  fixed-momentum control.
- *How computed:* eval energies and s.e.m. come from `slurm/parse_eval_energies.py` on
  the slurm .out files (blocked errors, 20k eval epochs). Best and final blocks come
  from `slurm/divergence_check.py` (100-epoch block means of the noclip training
  energy). References: carbon -37.8450, N -54.5892, O -75.0673, N2-eq -109.5423,
  CO -113.3255, N2-4.0 -109.2021 (an MLR spectroscopic value; compare arms). H4 has no
  benchmark.
"""


def build(url=None):
    blocks = [wr.H1("The experiment"), wr.MarkdownBlock(DESCRIPTION),
              wr.H1("Takeaways — F6"), wr.MarkdownBlock(TAKEAWAYS)]
    for title, fn in (("Eval energies", evals), ("Energy", energy),
                      ("Momentum", momentum), ("SS-SPRING probe internals", probe),
                      ("Step size and the norm cap", step)):
        blocks.append(wr.H1(title))
        for s in SYSTEMS:
            blocks += [wr.H2(f"{title} — {SYSTEMS[s][0]}"), fn(s)]
    if url:
        rep = wr.Report.from_url(url)
        rep.blocks = blocks
    else:
        rep = wr.Report(entity=ENTITY, project=HOST, blocks=blocks)
    rep.title = "F6 beta* guard from scratch vs PRIME-SR, SPRING and SS-SPRING — all molecules"
    rep.description = ("Phase F, F6: the beta* momentum guard as a method, 34 runs from "
                       "scratch at 100k on all seven systems. Stable, but 3-8x less "
                       "accurate.")
    rep.width = "fluid"  # from_url reads 'readable'; must be re-set before every save
    rep.save()
    print(rep.url)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--url", default=None, help="existing report to rebuild in place")
    build(ap.parse_args().url)
