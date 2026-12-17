"""Parse eval-phase energies from slurm .out files and backfill them into wandb.

WHY THIS EXISTS. vmcnet's eval phase restarts its step counter, so wandb drops it
entirely -- yet the eval energy is the publishable number (campaign log s6: "final
energies come from the eval phase, not a training tail"). The only surviving record is
the slurm .out file. Eval lines are distinguishable from training lines because they
lack the noclip parenthetical:

    training:  Epoch 49999, Energy: -5.45888e+01 (-5.45886e+01), Variance: ...
    eval:      Epoch     1, Energy: -5.45920e+01, Variance: ...

WHY IT GLOBS JOB IDS. An array that loses tasks to a node fault gets resubmitted under a
NEW slurm job id, so a single experiment ends up split across several
`slurm-<name>-<JOBID>_<IDX>.out` files. This walks every job id, keys results by array
index, and reports the reconciliation explicitly -- which cells are covered, which are
still missing, and (loudly) any index that completed twice, since a duplicate would
silently double-count in the arm means.

Usage, from the repo root:

    # what do we have?
    python slurm/parse_eval_energies.py --experiment E9 E11

    # write x_eval_* and tail-averaged x_final_* fields into wandb
    python slurm/parse_eval_energies.py --experiment E9 E11 --backfill

    # Phase D (100k). --project resolves per experiment, so E and D can be mixed:
    python slurm/parse_eval_energies.py --experiment D7 D9 D10 D11 --backfill
    python slurm/parse_eval_energies.py --experiment E10 D10        # 50k vs 100k

Safe to re-run: the backfill is idempotent, recomputing the same values in place.
"""

import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict
from glob import glob

import numpy as np

EVAL_RE = re.compile(
    r"Epoch\s+(\d+), Energy: (-?[\d.]+e[+-]\d+), "
    r"Variance: ([\d.]+e[+-]\d+), Accept ratio: ([\d.]+)"
)
# Training lines carry the noclip value in parentheses; always score on noclip
# (campaign log s6 -- the clipped energy is biased and the bias depends on nchains).
TRAIN_RE = re.compile(
    r"Epoch\s+(\d+), Energy: -?[\d.]+e[+-]\d+ \((-?[\d.]+e[+-]\d+)\), "
    r"Variance: [\d.]+e[+-]\d+ \(([\d.]+e[+-]\d+)\)"
)
EVAL_MARKER = "Completed VMC! Evaluating"
NO_GPU = "No visible GPU devices"
OOM = "RESOURCE_EXHAUSTED"

# Reference energies (Ha). Carbon: Chakravorty 1993. N/O: preset_configs/
# reference_energies.json. H4 has no literature benchmark -- compare arms only.
REFERENCES = {"N": -54.5892, "O": -75.0673, "carbon": -37.8450,
              "N2_eq": -109.5423, "CO": -113.3255,
              # Le Roy MLR4(6,8) spectroscopic potential via the SPRING paper. Unlike
              # the others this is not a clamped-nuclei electronic calculation, so it
              # carries mHa-level adiabatic/relativistic content -- fine for ranking
              # arms, flag the source when quoting an absolute error.
              "N2_4.0": -109.2021,
              # FCI/CBS, Lin, Goldshlager & Lin, arXiv:2112.03491, Table II.
              "H4_1.0": -1.4390}


def reference_for(system):
    """Reference energy in Ha, or None when the system has no literature benchmark.

    H4 is the case that matters: the in-repo -2.0301 is our own FCI/cc-pVTZ estimate
    and VMC goes BELOW it, so an "mHa above reference" number there is meaningless and
    would be negative. Campaign log s6: quote H4 as raw energies and compare arms to
    each other only. Callers must handle None rather than defaulting to zero.
    """
    return REFERENCES.get(system)


E9_ARMS = ["spring_mu0.95", "spring_mu0.99", "spring_mu0.995", "prime_sr", "ssu_defaults"]
E9_SYSTEMS = ["N", "O"]
E11_ARMS = ["spring_mu0.99", "spring_mu0.995", "prime_sr", "ssu_defaults"]
E11_ETAS = ["0.005", "0.05"]
E10_ARMS = ["spring_mu0.9", "spring_mu0.95", "prime_sr", "ssu_defaults",
            "spring_mu0.99", "spring_mu0.995"]
E10_SYSTEMS = ["N2_eq", "CO"]

# E7 was never registered here because of H4: it has no literature reference, so the
# mHa-above-reference path this file was built around does not apply to half its cells.
# reference_for() now returns None there and both report() and backfill() fall back to
# raw Ha, which makes E7 -- and therefore D7 -- parseable.
E7_ARMS = ["spring_default", "spring_tuned", "prime_sr", "ssu_defaults"]
E7_SYSTEMS = ["carbon", "H4"]
# E0's per-system grid picks, i.e. what "spring_tuned" means on each system. Carried
# from e7_headtohead_seeds.sbatch / d7_headtohead_seeds_100k.sbatch.
E7_TUNED_MU = {"carbon": 0.995, "H4": 0.8}

# ---- Phase D: the same four experiments at 100k epochs, the iteration count both the
# SPRING and PRIME-SR papers report at. Arms and index arithmetic are identical to the
# Phase B/C ancestors EXCEPT that D9/D10/D11 APPEND a mu=0.999 arm: the fixed-mu optimum
# sat at the TOP of the E9/E10/E11 grid on N, N2, CO and carbon at eta=0.005, so "tuned
# SPRING" there was censored rather than tuned. Appended, never inserted, so every
# pre-existing index keeps the meaning it had in Phase B/C and the two protocols can be
# compared cell by cell.
D7_ARMS, D7_SYSTEMS = E7_ARMS, E7_SYSTEMS
D9_ARMS = E9_ARMS + ["spring_mu0.999"]
D10_ARMS = E10_ARMS + ["spring_mu0.999"]
D11_ARMS = E11_ARMS + ["spring_mu0.999"]

METHOD = {
    "spring_default": "SPRING",   # E7/D7 naming: mu=0.99
    "spring_tuned": "SPRING",     # E7/D7 naming: E0's per-system pick, see E7_TUNED_MU
    "spring_mu0.9": "SPRING",
    "spring_mu0.95": "SPRING",
    "spring_mu0.99": "SPRING",
    "spring_mu0.995": "SPRING",
    "spring_mu0.999": "SPRING",
    "prime_sr": "PRIME-SR",
    "ssu_defaults": "SS-SPRING",
    # E19 varies only the norm constraint, so both arms are the same method.
    "ssu_cap0.01": "SS-SPRING",
    "ssu_nocap": "SS-SPRING",
    # Phase E baselines. Both come from the minsr_momentum optimizer; mu is what
    # separates them, so they are two arms rather than two methods in the code.
    "minsr": "MinSR",
    "minsr_m": "MinSR+M",
    # Phase F, F6: SS-SPRING + beta* guard + centre-first Gram, a new method rather
    # than an SS-SPRING arm, so it gets its own name in the arm means.
    "ssu_guard": "SS-SPRING+guard",
}
MU_NOMINAL = {"spring_mu0.9": 0.9, "spring_mu0.95": 0.95, "spring_mu0.99": 0.99,
              "spring_mu0.995": 0.995, "spring_mu0.999": 0.999,
              "spring_default": 0.99, "minsr": 0.0, "minsr_m": 0.9}
# "spring_tuned" is deliberately absent: its mu depends on the system, so the E7/D7 cell
# functions put x_mu_nominal straight into the row and backfill prefers that.

# Tail-averaged training metrics, for the summary panels. Keys that a given arm does
# not log (probe_* on the non-SS-SPRING arms) are skipped silently.
TAIL_METRICS = ["energy_noclip", "variance_noclip", "mu", "norm_cap_applied",
                "update_sq_norm_preclip", "probe_r_ip", "probe_res_norm", "accept_ratio"]
TAIL_FRAC = 0.12


def _e9_cell(idx):
    """Array index -> cell, mirroring e9_atoms_headtohead.sbatch exactly."""
    arm, system, seed = E9_ARMS[idx // 10], E9_SYSTEMS[(idx % 10) // 5], idx % 5
    return f"e9_{system}_{arm}_s{seed}", dict(
        x_experiment="E9", x_system=system, x_arm=arm, x_seed=seed, x_eta=0.02)


def _e11_cell(idx):
    """Array index -> cell, mirroring e11_eta_robustness_carbon.sbatch exactly."""
    arm, eta, seed = E11_ARMS[idx // 6], E11_ETAS[(idx % 6) // 3], idx % 3
    return f"e11_carbon_{arm}_eta{eta}_s{seed}", dict(
        x_experiment="E11", x_system="carbon", x_arm=arm, x_seed=seed, x_eta=float(eta))


def _e10_cell(idx):
    """Array index -> cell, mirroring e10_molecules_hometurf.sbatch exactly."""
    arm, system, seed = E10_ARMS[idx // 6], E10_SYSTEMS[(idx % 6) // 3], idx % 3
    return f"e10_{system}_{arm}_s{seed}", dict(
        x_experiment="E10", x_system=system, x_arm=arm, x_seed=seed, x_eta=0.002)


def _e7_like_cell(prefix, experiment, arms, systems, nseeds=5):
    """Shared factory for E7 and D7 -- identical arms, systems and index arithmetic."""
    def cell(idx):
        arm = arms[idx // (len(systems) * nseeds)]
        system = systems[(idx % (len(systems) * nseeds)) // nseeds]
        seed = idx % nseeds
        meta = dict(x_experiment=experiment, x_system=system, x_arm=arm, x_seed=seed,
                    x_eta=0.02)
        # spring_tuned's mu is per-system, so it cannot come from the MU_NOMINAL table.
        if arm == "spring_tuned":
            meta["x_mu_nominal"] = E7_TUNED_MU[system]
        return f"{prefix}_{system}_{arm}_s{seed}", meta
    return cell


_e7_cell = _e7_like_cell("e7", "E7", E7_ARMS, E7_SYSTEMS)
_d7_cell = _e7_like_cell("d7", "D7", D7_ARMS, D7_SYSTEMS)


def _d9_cell(idx):
    """Array index -> cell, mirroring d9_atoms_headtohead_100k.sbatch exactly."""
    arm, system, seed = D9_ARMS[idx // 10], E9_SYSTEMS[(idx % 10) // 5], idx % 5
    return f"d9_{system}_{arm}_s{seed}", dict(
        x_experiment="D9", x_system=system, x_arm=arm, x_seed=seed, x_eta=0.02)


def _d10_cell(idx):
    """Array index -> cell, mirroring d10_molecules_hometurf_100k.sbatch exactly."""
    arm, system, seed = D10_ARMS[idx // 6], E10_SYSTEMS[(idx % 6) // 3], idx % 3
    return f"d10_{system}_{arm}_s{seed}", dict(
        x_experiment="D10", x_system=system, x_arm=arm, x_seed=seed, x_eta=0.002)


def _d11_cell(idx):
    """Array index -> cell, mirroring d11_eta_robustness_carbon_100k.sbatch exactly."""
    arm, eta, seed = D11_ARMS[idx // 6], E11_ETAS[(idx % 6) // 3], idx % 3
    return f"d11_carbon_{arm}_eta{eta}_s{seed}", dict(
        x_experiment="D11", x_system="carbon", x_arm=arm, x_seed=seed, x_eta=float(eta))


# Phase E -- the two baseline columns the campaign never ran, plus the one system the
# SPRING paper's Table 1 has and this campaign does not. All at the Phase D 100k
# protocol. eta is per ARM here, not per experiment: the SPRING paper tunes each method
# separately (MinSR 0.1 / MinSR+M 0.2 on atoms, both 0.02 on molecules), so the cell
# functions below carry it rather than the registry.
E12_ARMS, E12_ETAS = ["minsr", "minsr_m"], {"minsr": 0.1, "minsr_m": 0.2}
E12_SYSTEMS = ["carbon", "N", "O"]
E13_ARMS, E13_SYSTEMS = ["minsr", "minsr_m"], ["N2_eq", "N2_4.0", "CO"]
E14_ARMS = ["spring_mu0.99", "prime_sr", "ssu_defaults"]


def _e12_cell(idx):
    """Array index -> cell, mirroring e12_baselines_atoms_100k.sbatch exactly."""
    arm, system, seed = E12_ARMS[idx // 15], E12_SYSTEMS[(idx % 15) // 5], idx % 5
    return f"e12_{system}_{arm}_s{seed}", dict(
        x_experiment="E12", x_system=system, x_arm=arm, x_seed=seed,
        x_eta=E12_ETAS[arm])


def _e13_cell(idx):
    """Array index -> cell, mirroring e13_baselines_molecules_100k.sbatch exactly."""
    arm, system, seed = E13_ARMS[idx // 9], E13_SYSTEMS[(idx % 9) // 3], idx % 3
    return f"e13_{system}_{arm}_s{seed}", dict(
        x_experiment="E13", x_system=system, x_arm=arm, x_seed=seed, x_eta=0.02)


def _e14_cell(idx):
    """Array index -> cell, mirroring e14_n2_stretched_100k.sbatch exactly."""
    arm, seed = E14_ARMS[idx // 3], idx % 3
    return f"e14_N2_4.0_{arm}_s{seed}", dict(
        x_experiment="E14", x_system="N2_4.0", x_arm=arm, x_seed=seed, x_eta=0.002)


def _e15_cell(idx):
    """Array index -> cell, mirroring e15_n2_stretched_seedcheck.sbatch exactly.

    Seeds start at 3: E14 already spent 0-2 on this cell, and E15 exists to add fresh
    ones. Most of these runs are expected to diverge and so carry no eval energy at
    all -- that is the result, not a parse failure. Use divergence_check.py for the
    stability verdict; this registry entry is only so a SURVIVING seed's energy can be
    extracted and compared against E14's SPRING and PRIME-SR cells.
    """
    seed = idx + 3
    return f"e15_N2_4.0_ssu_defaults_s{seed}", dict(
        x_experiment="E15", x_system="N2_4.0", x_arm="ssu_defaults", x_seed=seed,
        x_eta=0.002)


def _i4_cell(idx):
    """Array index -> cell, mirroring i4_n2_gram_damping_100k.sbatch exactly.

    Tasks 0-7 are SS-SPRING with the damping tied to the Gram scale (seeds 0-7);
    tasks 8-9 are the unchanged control (seeds 0-1), which is expected to diverge and
    so to carry no eval energy.
    """
    arm, seed = ("ssu_reldamp", idx) if idx < 8 else ("ssu_absdamp", idx - 8)
    return f"i4_N2_4.0_{arm}_s{seed}", dict(
        x_experiment="I4", x_system="N2_4.0", x_arm=arm, x_seed=seed, x_eta=0.002)


def _i5_cell(idx):
    """Array index -> cell, mirroring i5_table_gram_damping_100k.sbatch exactly.

    SS-SPRING with the damping tied to the Gram scale on the table systems other than
    N2 at 4.0 Bohr. Tasks 0-19: carbon, N, O, H4 (5 seeds each, eta 0.02); tasks
    20-25: N2_eq, CO (3 seeds each, eta 0.002). Compare each against the ssu_defaults
    arm of D7 (carbon, H4), D9 (N, O) and D10 (N2_eq, CO).
    """
    if idx < 20:
        system, seed, eta = ("carbon", "N", "O", "H4")[idx // 5], idx % 5, 0.02
    else:
        system, seed, eta = ("N2_eq", "CO")[(idx - 20) // 3], (idx - 20) % 3, 0.002
    return f"i5_{system}_ssu_reldamp_s{seed}", dict(
        x_experiment="I5", x_system=system, x_arm="ssu_reldamp", x_seed=seed,
        x_eta=eta)


def _e16_cell(idx):
    """Array index -> cell, mirroring e16_n2_stretched_spring_mu0995.sbatch exactly.

    Index IS the seed: E16 deliberately reuses E14's seeds 0-2 rather than taking fresh
    ones, because the question is a paired one -- what does mu=0.99 -> 0.995 do to this
    cell, holding the init fixed. Parse it alongside E14 (`--experiment E14 E16`) and
    read the two spring arms against each other seed by seed; the arm means alone hide
    the pairing that makes three seeds worth anything here.
    """
    return f"e16_N2_4.0_spring_mu0.995_s{idx}", dict(
        x_experiment="E16", x_system="N2_4.0", x_arm="spring_mu0.995", x_seed=idx,
        x_eta=0.002)


def _e17_cell(idx):
    """Array index -> cell, mirroring e17_n2_stretched_eta_sweep.sbatch exactly.

    idx // 3 picks the eta, idx % 3 is the seed. The seeds are E14's own 0-2 rather than
    fresh ones, deliberately: every E17 cell pairs with an E14 ssu_defaults cell at the
    same init, and a halved-eta result is only worth reading against its own twin. Cells
    that diverge carry no eval energy at all -- that is the result, not a parse failure;
    divergence_check.py is what answers the stability question.
    """
    eta = ("0.001", "0.0005")[idx // 3]
    seed = idx % 3
    return f"e17_N2_4.0_ssu_defaults_eta{eta}_s{seed}", dict(
        x_experiment="E17", x_system="N2_4.0", x_arm="ssu_defaults", x_seed=seed,
        x_eta=float(eta))


def _e18_cell(idx):
    """Array index -> cell, mirroring e18_n2_stretched_eta0015.sbatch exactly.

    Index IS the seed. Seeds 0-2 are E14's and E17's own, deliberately: eta=0.0015 only
    means something read against the same init at 0.002 and 0.001, so parse the three
    together (`--experiment E14 E17 E18`) rather than quoting E18's mean on its own.
    """
    return f"e18_N2_4.0_ssu_defaults_eta0.0015_s{idx}", dict(
        x_experiment="E18", x_system="N2_4.0", x_arm="ssu_defaults", x_seed=idx,
        x_eta=0.0015)


def _e19_cell(idx):
    """Array index -> cell, mirroring e19_n2_stretched_normcap.sbatch exactly.

    idx // 3 picks the arm (norm_constraint=1e-2, then constrain_norm=False), idx % 3 is
    the seed. eta is 0.002 in BOTH arms -- unchanged from E14, deliberately, because the
    point is to keep the raw step large while removing the sustained capping. Seeds 0-2
    are E14's own, which diverged 3/3 under C=1e-3, so every cell is a paired
    counterfactual on an init known to fail. Diverged cells carry no eval energy, which
    is a result rather than a parse failure.
    """
    arm = ("ssu_cap0.01", "ssu_nocap")[idx // 3]
    seed = idx % 3
    return f"e19_N2_4.0_{arm}_s{seed}", dict(
        x_experiment="E19", x_system="N2_4.0", x_arm=arm, x_seed=seed, x_eta=0.002)


# Phase F, F6: one arm (ssu_guard) on every system, the index layout of
# f6_guard_scratch_100k.sbatch. (system, first index, nseeds, eta), in index order.
F6_BLOCKS = [("N2_4.0", 0, 8, 0.002), ("N2_eq", 8, 3, 0.002), ("CO", 11, 3, 0.002),
             ("carbon", 14, 5, 0.02), ("H4", 19, 5, 0.02), ("N", 24, 5, 0.02),
             ("O", 29, 5, 0.02)]


def _f6_cell(idx):
    """Array index -> cell, mirroring f6_guard_scratch_100k.sbatch exactly.

    Seed s pairs with the original seed-s cell of the same system (E14/E15 on N2_4.0,
    D10, D7, D9): same init, same eta, same eval phase. Parse them together, e.g.
    `--experiment F6 D7 D9 D10 E14 E15`, and read F6 against them cell by cell.
    """
    for system, first, nseeds, eta in F6_BLOCKS:
        if first <= idx < first + nseeds:
            seed = idx - first
            return f"f6_{system}_ssu_guard_s{seed}", dict(
                x_experiment="F6", x_system=system, x_arm="ssu_guard", x_seed=seed,
                x_eta=eta)
    raise IndexError(f"F6 has no array index {idx}")


# Phase G: the ORIGINAL code (tag ss-spring-original) on more strongly correlated
# systems, mirroring g1_n2_bond_scan / g2_heavy_strong_correlation /
# g3_hydrogen_strong_correlation.sbatch. SS-SPRING (5 seeds) first at
# system_index*5 + seed, then SPRING(0.99) (3 seeds) at
# nsys*5 + system_index*3 + seed -- the comparison arm, since most of these systems
# have no reference energy. G4/G5 (g4_c2_stretch_scan, g5_co_stretch_scan) stretch C2
# and CO to the N2 scan's ratios; G5 then appends extra SS-SPRING seeds (G_EXTRA).
G_SYSTEMS = {"G1": (["N2_2.4", "N2_2.8", "N2_3.2", "N2_3.6"], 0.002),
             "G2": (["C2", "CO_4.0"], 0.002),
             "G3": (["H10_1.8", "H10_3.6", "H4_1.0"], 0.02),
             "G4": (["C2_3.26", "C2_3.73", "C2_4.19", "C2_4.66"], 0.002),
             "G5": (["CO_3.02", "CO_3.45", "CO_3.88", "CO_4.31"], 0.002)}
# experiment -> (system, seeds) of SS-SPRING runs appended after the two arms.
G_EXTRA = {"G5": ("CO_4.0", [5, 6, 7, 8, 9])}


def g_arm_system_seed(experiment, idx):
    """Array index -> (arm, system, seed) for a Phase G experiment."""
    systems = G_SYSTEMS[experiment][0]
    nssu = len(systems) * 5
    if idx < nssu:
        return "ssu_defaults", systems[idx // 5], idx % 5
    j = idx - nssu
    if j < len(systems) * 3:
        return "spring_mu0.99", systems[j // 3], j % 3
    system, seeds = G_EXTRA[experiment]
    return "ssu_defaults", system, seeds[j - len(systems) * 3]


def g_ntasks(experiment):
    extra = len(G_EXTRA[experiment][1]) if experiment in G_EXTRA else 0
    return len(G_SYSTEMS[experiment][0]) * (5 + 3) + extra


def _g_cell(experiment):
    eta = G_SYSTEMS[experiment][1]

    def cell(idx):
        arm, system, seed = g_arm_system_seed(experiment, idx)
        return f"{experiment.lower()}_{system}_{arm}_s{seed}", dict(
            x_experiment=experiment, x_system=system, x_arm=arm, x_seed=seed,
            x_eta=eta)
    return cell


# `group_by` is how report() keys the per-arm summary: "system" for the multi-system
# experiments, "eta" for the learning-rate sweeps. `project` is the wandb project the
# runs land in, so E and D experiments can be parsed in one invocation without the
# backfill writing to the wrong place.
#
# NOTE ON THE GLOBS. The D patterns are `slurm-d*` precisely because the Phase B/C
# patterns below are prefix matches: a job named `e9-atoms-100k` would be swept up by
# `slurm-e9-atoms-*` and averaged into the 50k results with no error. Keep the D job
# names starting with `d`.
EXPERIMENTS = {
    "E7": dict(pattern="slurm-e7-headtohead-*_{idx}.out", ntasks=40, cell=_e7_cell,
               nepochs=50000, group_by="system", project="vmcnet-phase-b"),
    "E9": dict(pattern="slurm-e9-atoms-*_{idx}.out", ntasks=50, cell=_e9_cell,
               nepochs=50000, group_by="system", project="vmcnet-phase-c"),
    "E11": dict(pattern="slurm-e11-eta-robust-*_{idx}.out", ntasks=24, cell=_e11_cell,
                nepochs=50000, group_by="eta", project="vmcnet-phase-c"),
    "E10": dict(pattern="slurm-e10-hometurf-*_{idx}.out", ntasks=36, cell=_e10_cell,
                nepochs=50000, group_by="system", project="vmcnet-phase-c"),
    "D7": dict(pattern="slurm-d7-headtohead-*_{idx}.out", ntasks=40, cell=_d7_cell,
               nepochs=100000, group_by="system", project="vmcnet-phase-d"),
    "D9": dict(pattern="slurm-d9-atoms-*_{idx}.out", ntasks=60, cell=_d9_cell,
               nepochs=100000, group_by="system", project="vmcnet-phase-d"),
    "D11": dict(pattern="slurm-d11-eta-robust-*_{idx}.out", ntasks=30, cell=_d11_cell,
                nepochs=100000, group_by="eta", project="vmcnet-phase-d"),
    "D10": dict(pattern="slurm-d10-hometurf-*_{idx}.out", ntasks=42, cell=_d10_cell,
                nepochs=100000, group_by="system", project="vmcnet-phase-d"),
    "E12": dict(pattern="slurm-e12-baselines-atoms-*_{idx}.out", ntasks=30,
                cell=_e12_cell, nepochs=100000, group_by="system",
                project="vmcnet-phase-e"),
    "E13": dict(pattern="slurm-e13-baselines-mol-*_{idx}.out", ntasks=18,
                cell=_e13_cell, nepochs=100000, group_by="system",
                project="vmcnet-phase-e"),
    "E14": dict(pattern="slurm-e14-n2-stretched-*_{idx}.out", ntasks=9,
                cell=_e14_cell, nepochs=100000, group_by="system",
                project="vmcnet-phase-e"),
    "E15": dict(pattern="slurm-e15-n2-seedcheck-*_{idx}.out", ntasks=5,
                cell=_e15_cell, nepochs=100000, group_by="system",
                project="vmcnet-phase-e"),
    "I4": dict(pattern="slurm-i4-n2-gram-damping-*_{idx}.out", ntasks=10,
               cell=_i4_cell, nepochs=100000, group_by="system",
               project="vmcnet-phase-i"),
    "I5": dict(pattern="slurm-i5-table-gram-damping-*_{idx}.out", ntasks=26,
               cell=_i5_cell, nepochs=100000, group_by="system",
               project="vmcnet-phase-i"),
    "E16": dict(pattern="slurm-e16-n2-mu0995-*_{idx}.out", ntasks=3,
                cell=_e16_cell, nepochs=100000, group_by="system",
                project="vmcnet-phase-e"),
    "E17": dict(pattern="slurm-e17-n2-eta-*_{idx}.out", ntasks=6,
                cell=_e17_cell, nepochs=100000, group_by="eta",
                project="vmcnet-phase-e"),
    "E18": dict(pattern="slurm-e18-n2-eta0015-*_{idx}.out", ntasks=3,
                cell=_e18_cell, nepochs=100000, group_by="eta",
                project="vmcnet-phase-e"),
    # group_by="system" not "eta": both E19 arms share eta=0.002 and differ in the norm
    # constraint, so keying the summary on eta would merge them into one row.
    "E19": dict(pattern="slurm-e19-n2-normcap-*_{idx}.out", ntasks=6,
                cell=_e19_cell, nepochs=100000, group_by="system",
                project="vmcnet-phase-e"),
    "F6": dict(pattern="slurm-f6-guard-100k-*_{idx}.out", ntasks=34,
               cell=_f6_cell, nepochs=100000, group_by="system",
               project="vmcnet-phase-f"),
    "G1": dict(pattern="slurm-g1-n2-scan-*_{idx}.out", ntasks=g_ntasks("G1"),
               cell=_g_cell("G1"), nepochs=100000, group_by="system",
               project="vmcnet-phase-g"),
    "G2": dict(pattern="slurm-g2-heavy-strongcorr-*_{idx}.out", ntasks=g_ntasks("G2"),
               cell=_g_cell("G2"), nepochs=100000, group_by="system",
               project="vmcnet-phase-g"),
    "G3": dict(pattern="slurm-g3-hydrogen-strongcorr-*_{idx}.out",
               ntasks=g_ntasks("G3"),
               cell=_g_cell("G3"), nepochs=100000, group_by="system",
               project="vmcnet-phase-g"),
    "G4": dict(pattern="slurm-g4-c2-scan-*_{idx}.out", ntasks=g_ntasks("G4"),
               cell=_g_cell("G4"), nepochs=100000, group_by="system",
               project="vmcnet-phase-g"),
    "G5": dict(pattern="slurm-g5-co-scan-*_{idx}.out", ntasks=g_ntasks("G5"),
               cell=_g_cell("G5"), nepochs=100000, group_by="system",
               project="vmcnet-phase-g"),
}


def blocked_error(values, nblocks=50):
    """Standard error of the mean via blocking, to absorb autocorrelation."""
    values = np.asarray(values)
    usable = len(values) // nblocks * nblocks
    if usable == 0:
        return float("nan")
    means = values[:usable].reshape(nblocks, -1).mean(axis=1)
    return float(means.std(ddof=1) / np.sqrt(nblocks))


def parse_out_file(path):
    """Statistics from one .out file.

    Returns a dict describing how far the run got. `eval_energy` is present only when
    the eval phase actually produced epochs -- that is the publishable number. When
    training finishes but eval dies (e.g. the eval walker count OOMs on a bigger
    system), the training tail is reported instead and flagged, because a training tail
    is NOT interchangeable with an eval energy (campaign log s6).
    """
    with open(path, errors="replace") as handle:
        text = handle.read()

    train_epochs, train_e, train_v = [], [], []
    for match in TRAIN_RE.finditer(text):
        train_epochs.append(int(match.group(1)))
        train_e.append(float(match.group(2)))
        train_v.append(float(match.group(3)))

    out = dict(source=os.path.basename(path))
    if train_epochs:
        out["last_train_epoch"] = max(train_epochs)
        tail = max(1, int(len(train_e) * TAIL_FRAC))
        out["train_tail_energy"] = float(np.mean(train_e[-tail:]))
        out["train_tail_variance"] = float(np.mean(train_v[-tail:]))

    if EVAL_MARKER not in text:
        # No training lines and no eval marker -> this file has nothing for us. An
        # eval-only recovery run (vmc.nepochs=0 off a checkpoint) legitimately has no
        # training lines, so absence of training alone must not disqualify a file.
        if not train_epochs:
            return None
        out["reached_eval"] = False
        return out
    out["reached_eval"] = True

    energies, variances, accepts = [], [], []
    for line in text.split(EVAL_MARKER, 1)[1].splitlines():
        if "(" in line:  # a training line; eval lines have no noclip parenthetical
            continue
        match = EVAL_RE.search(line)
        if match:
            energies.append(float(match.group(2)))
            variances.append(float(match.group(3)))
            accepts.append(float(match.group(4)))
    if not energies:
        out["eval_failed"] = "OOM" if OOM in text else "NO_EVAL_EPOCHS"
        return out

    energies = np.array(energies)
    out.update(
        n_eval=len(energies),
        eval_energy=float(energies.mean()),
        eval_energy_err=blocked_error(energies),
        eval_variance=float(np.mean(variances)),
        eval_accept=float(np.mean(accepts)),
    )
    return out


def collect(experiment, repo):
    """One row per array index, preferring the .out that got furthest."""
    spec = EXPERIMENTS[experiment]
    nepochs = spec.get("nepochs")
    rows, duplicates = [], []
    for idx in range(spec["ntasks"]):
        name, meta = spec["cell"](idx)
        paths = sorted(glob(os.path.join(repo, spec["pattern"].format(idx=idx))))
        # A file the filesystem cannot read (EIO on Savio scratch, 2026-10-12) is
        # skipped and named, not fatal: one bad file must not hide every other cell.
        parsed, bad = [], []
        for p in paths:
            try:
                s = parse_out_file(p)
            except OSError as err:
                bad.append(p)
                print(f"  !! {experiment} idx {idx}: cannot read {p}: {err}")
                continue
            if s:
                parsed.append((p, s))
        paths = [p for p in paths if p not in bad]
        with_eval = [(p, s) for p, s in parsed if "eval_energy" in s]
        if len(with_eval) > 1:
            duplicates.append((name, [os.path.basename(p) for p, _ in with_eval]))

        if with_eval:
            path, stats = max(with_eval, key=lambda ps: os.path.getmtime(ps[0]))
            # An eval-only recovery run carries no training lines. Merge the training
            # fields back in from whichever file actually did the training, so the
            # tail-vs-eval comparison stays available after a salvage.
            if "train_tail_energy" not in stats:
                trained = [s for _, s in parsed if "train_tail_energy" in s]
                if trained:
                    best = max(trained, key=lambda s: s["last_train_epoch"])
                    stats = {**{k: v for k, v in best.items() if k != "source"}, **stats}
            rows.append(dict(name=name, idx=idx, status="OK", **meta, **stats))
            continue
        if parsed:
            # Training data exists but no eval energy. Distinguish "training finished,
            # eval blew up" (salvageable from a checkpoint) from "training died".
            path, stats = max(parsed, key=lambda ps: ps[1]["last_train_epoch"])
            done = nepochs is None or stats["last_train_epoch"] >= nepochs - 10
            if stats.get("eval_failed") == "OOM":
                status = "EVAL_OOM" if done else "EVAL_OOM_TRAIN_SHORT"
            elif not done:
                status = "TRAIN_INCOMPLETE"
            else:
                status = "NO_EVAL"
            rows.append(dict(name=name, idx=idx, status=status, **meta, **stats))
            continue

        if not paths and bad:
            why = "UNREADABLE"  # do not resubmit: the run may be fine, the file is not
        elif not paths:
            why = "NO_OUT_FILE"
        elif any(NO_GPU in open(p, errors="replace").read(4000) for p in paths):
            why = "CUDA_NO_DEVICE"
        else:
            why = "NO_EVAL"
        rows.append(dict(name=name, idx=idx, status=why, **meta))
    return rows, duplicates


def compress(indices):
    """[7,10,16,17] -> '7,10,16-17', ready to paste after sbatch --array=."""
    if not indices:
        return ""
    parts, start, prev = [], indices[0], indices[0]
    for i in indices[1:] + [None]:
        if i != prev + 1:
            parts.append(str(start) if start == prev else f"{start}-{prev}")
            start = i
        prev = i
    return ",".join(parts)


SCRIPTS = {"E7": "e7_headtohead_seeds",
           "E9": "e9_atoms_headtohead", "E10": "e10_molecules_hometurf",
           "E11": "e11_eta_robustness_carbon",
           "D7": "d7_headtohead_seeds_100k", "D9": "d9_atoms_headtohead_100k",
           "D10": "d10_molecules_hometurf_100k",
           "D11": "d11_eta_robustness_carbon_100k",
           "E12": "e12_baselines_atoms_100k",
           "E13": "e13_baselines_molecules_100k",
           "E14": "e14_n2_stretched_100k",
           "E15": "e15_n2_stretched_seedcheck",
           "E16": "e16_n2_stretched_spring_mu0995",
           "E17": "e17_n2_stretched_eta_sweep",
           "E18": "e18_n2_stretched_eta0015",
           "E19": "e19_n2_stretched_normcap",
           "F6": "f6_guard_scratch_100k",
           "G1": "g1_n2_bond_scan",
           "G2": "g2_heavy_strong_correlation",
           "G3": "g3_hydrogen_strong_correlation",
           "G4": "g4_c2_stretch_scan",
           "G5": "g5_co_stretch_scan",
           "I4": "i4_n2_gram_damping_100k",
           "I5": "i5_table_gram_damping_100k"}


def report(experiment, rows, duplicates):
    ok = [r for r in rows if r["status"] == "OK"]
    counts = Counter(r["status"] for r in rows)
    print(f"=== {experiment}: {len(ok)}/{len(rows)} runs with an EVAL energy")
    if set(counts) - {"OK"}:
        print(f"    statuses: {dict(counts)}")

    if duplicates:
        print("  !! DUPLICATE COMPLETIONS -- the same cell ran more than once. wandb "
              "allows duplicate run names, so these would double-count in arm means:")
        for name, files in duplicates:
            print(f"     {name}: {files}")

    # Fall back to training tails only when no eval energy exists anywhere, and say so
    # loudly -- a training tail is not comparable to an eval energy.
    using_tail = not ok and any("train_tail_energy" in r for r in rows)
    scored = [r for r in rows if ("train_tail_energy" in r if using_tail else r in ok)]
    if using_tail:
        scored = [r for r in scored
                  if r["status"] in ("EVAL_OOM", "NO_EVAL")]  # exclude short training
        print("  !! NO EVAL ENERGIES EXIST. Falling back to the TRAINING TAIL (last "
              f"{TAIL_FRAC:.0%} of noclip training energy). These are NOT comparable to "
              "the eval numbers quoted for other experiments -- see campaign log s6.")

    key_field = "train_tail_energy" if using_tail else "eval_energy"
    group_by = EXPERIMENTS[experiment].get("group_by", "system")
    by_arm = defaultdict(list)
    for r in scored:
        first = r["x_system"] if group_by == "system" else r["x_eta"]
        key = (first, r["x_arm"])
        by_arm[key].append(r)
    if by_arm:
        label = "mean (TAIL)" if using_tail else "mean"
        print(f"  {'cell':<34} {'n':>2}  {'seeds':<12} {label:>13} {'sem':>8} "
              f"{'worst':>13}  units")
        for key in sorted(by_arm, key=str):
            rs = sorted(by_arm[key], key=lambda r: r["x_seed"])
            ref = reference_for(rs[0]["x_system"])
            # No literature benchmark (H4) -> report RAW Ha. Do not silently substitute
            # a reference of zero, and do not put raw Ha in a column labelled mHa.
            if ref is None:
                d = np.array([r[key_field] for r in rs])
                units, fmt = "Ha (raw, no benchmark)", ".5f"
            else:
                d = np.array([(r[key_field] - ref) * 1000 for r in rs])
                units, fmt = "mHa above reference", ".3f"
            sem = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
            print(f"  {str(key):<34} {len(d):>2}  {str([r['x_seed'] for r in rs]):<12} "
                  f"{d.mean():>13{fmt}} {sem:>8{fmt}} {d.max():>13{fmt}}  {units}")

    oom = sorted(r["idx"] for r in rows if r["status"] == "EVAL_OOM")
    if oom:
        nep = EXPERIMENTS[experiment].get("nepochs")
        print(f"\n  {len(oom)} run(s) FINISHED TRAINING and then ran out of memory "
              f"entering eval. Do NOT retrain these -- the {nep} training epochs are "
              f"done and checkpointed. Re-run the eval phase alone from the final "
              f"regular checkpoint (`checkpoints/{nep}.npz`, NOT "
              f"`best_checkpoint.npz`, which is selected on best running energy and "
              f"would bias each arm "
              f"differently) with a smaller `--config.eval.nchains`. See "
              f"slurm/e10_eval_recovery.sbatch for the working pattern.")
    resubmit = sorted(r["idx"] for r in rows
                      if r["status"] in ("NO_OUT_FILE", "CUDA_NO_DEVICE",
                                         "TRAIN_INCOMPLETE", "EVAL_OOM_TRAIN_SHORT"))
    if resubmit:
        print(f"\n  {len(resubmit)} cell(s) need a real rerun (no usable training). "
              f"Resubmit exactly these:")
        print(f"    sbatch --array={compress(resubmit)} "
              f"slurm/{SCRIPTS[experiment]}.sbatch")
    if not oom and not resubmit:
        print("\n  Complete -- every cell has an eval energy.")
    print()


def backfill(rows, entity, project):
    """Write x_* config and summary fields onto the matching wandb runs."""
    import wandb

    parsed = {r["name"]: r for r in rows}
    api = wandb.Api(timeout=120)
    runs = [r for r in api.runs(f"{entity}/{project}") if r.name in parsed]
    print(f"backfilling {len(runs)} wandb run(s)")

    seen = defaultdict(int)
    for i, run in enumerate(runs):
        seen[run.name] += 1
        row = parsed[run.name]
        config = dict(x_experiment=row["x_experiment"], x_system=row["x_system"],
                      x_arm=row["x_arm"], x_seed=row["x_seed"], x_eta=row["x_eta"],
                      x_method=METHOD[row["x_arm"]],
                      # Derived from METHOD rather than a list of arm names: E19's
                      # SS-SPRING arms are not named ssu_defaults, and a hard-coded
                      # list silently wrote x_adaptive=False on them.
                      x_adaptive=METHOD[row["x_arm"]]
                      in ("PRIME-SR", "SS-SPRING", "SS-SPRING+guard"),
                      x_nepochs=EXPERIMENTS[row["x_experiment"]]["nepochs"])
        # Row-supplied mu wins: E7/D7's "spring_tuned" has a per-system mu that no
        # arm-keyed table can express.
        mu_nominal = row.get("x_mu_nominal", MU_NOMINAL.get(row["x_arm"]))
        if mu_nominal is not None:
            config["x_mu_nominal"] = mu_nominal

        summary = {}
        # None for H4 -- no literature benchmark, so the mHa fields are simply not
        # written rather than computed against a fabricated zero. x_eval_energy is the
        # raw Ha value and is always present, so H4 panels plot that instead.
        ref = reference_for(row["x_system"])
        if row["status"] == "OK":
            summary["x_eval_energy"] = row["eval_energy"]
            summary["x_eval_energy_err"] = row["eval_energy_err"]
            summary["x_eval_variance"] = row["eval_variance"]
            if ref is not None:
                summary["x_eval_mHa"] = (row["eval_energy"] - ref) * 1000.0
            summary["x_eval_nepochs"] = row["n_eval"]
        # Deliberately a DIFFERENT field name from x_eval_mHa. A training tail is not
        # an eval energy and must never silently land in the same panel as one.
        #
        # Only write a tail for a run whose training actually finished. A "tail" over a
        # run killed at epoch 1200 of 50000 is a pre-crash average, and it reads ~1124
        # mHa against real arm values of ~11 -- left in a summary panel it destroys the
        # axis and silently presents a crash as a result.
        incomplete = row["status"] in ("TRAIN_INCOMPLETE", "EVAL_OOM_TRAIN_SHORT")
        if "train_tail_energy" in row and not incomplete:
            summary["x_train_tail_energy"] = row["train_tail_energy"]
            if ref is not None:
                summary["x_train_tail_mHa"] = (row["train_tail_energy"] - ref) * 1000.0
            summary["x_train_tail_variance"] = row["train_tail_variance"]
        if "last_train_epoch" in row:
            summary["x_last_train_epoch"] = row["last_train_epoch"]
        summary["x_status"] = row["status"]

        # Same reasoning as the training tail above: a tail average off a killed run is
        # a pre-crash number, not a converged one. Skip it so summary panels show
        # survivors only; x_status and x_last_train_epoch still record the failure.
        keys = [] if incomplete else [k for k in TAIL_METRICS if k in run.summary]
        if keys:
            history = run.history(keys=keys, samples=4000, pandas=False)
            for key in keys:
                vals = np.array([h.get(key) for h in history
                                 if isinstance(h.get(key), (int, float))], float)
                vals = vals[np.isfinite(vals)]
                if vals.size:
                    n = max(1, int(vals.size * TAIL_FRAC))
                    summary[f"x_final_{key}"] = float(vals[-n:].mean())
        summary["x_last_step"] = int(run.summary.get("_step", 0))

        run.config.update(config)
        run.update()
        for key, value in summary.items():
            run.summary[key] = value
        run.summary.update()
        if (i + 1) % 10 == 0:
            print(f"  {i + 1}/{len(runs)}", flush=True)

    dupes = {n: c for n, c in seen.items() if c > 1}
    if dupes:
        print(f"\n!! {len(dupes)} run name(s) appear more than once in wandb -- a "
              f"resubmitted cell was synced alongside its original. Delete the stale "
              f"run before reporting, or arm means double-count: {sorted(dupes)}")
    missing_in_wandb = sorted(
        r["name"] for r in rows
        if r["status"] == "OK" and r["name"] not in {x.name for x in runs})
    if missing_in_wandb:
        print(f"\n!! {len(missing_in_wandb)} completed run(s) have a .out file but no "
              f"wandb run -- sync them from a login node with `bash slurm/sync_wandb.sh` "
              f"(unfiltered): {missing_in_wandb}")
    print("\nDone.")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", nargs="+", default=["E9", "E11"],
                        choices=sorted(EXPERIMENTS))
    parser.add_argument("--repo", default=".", help="directory holding the .out files")
    parser.add_argument("--json", default=None, help="write parsed rows here")
    parser.add_argument("--backfill", action="store_true",
                        help="write x_* fields into wandb (idempotent)")
    parser.add_argument("--entity", default="ren27-university-of-california-berkeley")
    parser.add_argument("--project", default=None,
                        help="override the wandb project; by default each experiment "
                             "backfills into its own (phase-b/c for E*, "
                             "phase-d for D*)")
    args = parser.parse_args()

    all_rows = []
    for experiment in args.experiment:
        rows, duplicates = collect(experiment, args.repo)
        report(experiment, rows, duplicates)
        all_rows += rows

    if args.json:
        with open(args.json, "w") as handle:
            json.dump(all_rows, handle, indent=1)
        print(f"wrote {args.json}")

    if args.backfill:
        usable = [r for r in all_rows
                  if "train_tail_energy" in r or r["status"] == "OK"]
        # Group by project before writing. E* runs live in vmcnet-phase-b/c and D* in
        # vmcnet-phase-d, so a single --project would silently find no matching runs for
        # half the rows and report them as "missing in wandb".
        by_project = defaultdict(list)
        for row in usable:
            project = args.project or EXPERIMENTS[row["x_experiment"]]["project"]
            by_project[project].append(row)
        for project, project_rows in sorted(by_project.items()):
            print(f"\n--- wandb project: {project}")
            backfill(project_rows, args.entity, project)


if __name__ == "__main__":
    sys.exit(main())
