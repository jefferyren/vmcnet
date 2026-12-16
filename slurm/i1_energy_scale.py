"""I1: measure the energy scale h that turns the learning rate into a Kaczmarz++ step.

THE QUESTION. SPRING's step is eta = eta1 * eta2: a natural-gradient step eta1 times a
Kaczmarz++ step eta2 (arXiv:2508.21022, eqs. 93-95). Only the product enters the main
iteration, but the SS-SPRING probe has to pick one: it runs Kaczmarz++ on a static
system with step probe_lr = eta, i.e. it assumes eta1 = 1. Linearising the main
iteration about a solution gives

    main :  phi' = beta (I - P_S) phi + J_S^+ [L J e]_S ,   e' = e - eta phi'
    probe:  phi' = beta (I - P_S) phi + J_S^+ [  J e]_S ,   e' = e - probe_lr phi'

where L f = -1/2 lap f - grad(log psi).grad f is the generator that maps a move f of
log|psi| to the resulting change of the local energy. The probe is the main iteration
with L replaced by the identity. If L ~ h along the directions the optimizer moves in,
the probe matches the main iteration when probe_lr = eta * h, so eta1 = 1/h and
eta2 = eta * h, and h is an energy in Hartree that can be measured. The probe as run
assumes h = 1 Ha. Because the controller's beta rises as the probe step falls (E17),
h >> 1 would mean the probe certifies more momentum than the main iteration tolerates.

WHAT THIS SCRIPT DOES, for each checkpoint (theta is never updated):
  1. Rebuild the run's own update at that checkpoint on a fresh block of walkers (the
     "build" walkers): the module's SS-SPRING (or SPRING) step with the checkpoint's
     momentum and beta, the scheduled learning rate, and the norm cap.
  2. Draw a second, later block of walkers ("held"), which the update has not seen.
  3. For each direction u below, with f = J u the move of log|psi| along u, estimate
     the Rayleigh quotient h(u) = <f, L f> / <f, f> on both blocks:
       lin   cov(f, L f) / var(f)                    L f = d E_L / d theta . u (JVP)
       linc  as lin, but walkers whose local energy is outside the run's clipping
             window contribute no response (what the clipped gradient sees)
       dir   (1/2) E|grad_x f|^2 / var(f)            Dirichlet form, no Laplacian
     and for the applied update only, by finite difference on the same walkers:
       fd    cov(f, E_L(theta + dtheta) - E_L(theta)) / var(f)
       fdc   the same with both local-energy sets clipped as the run clips them
     lin is the reference. fd must agree with it (it does when the step is in the
     linear regime); that agreement is the check that the measurement is sound. dir
     equals lin only for a nodeless state: for fermions it has infinite expectation
     for any direction that moves the nodes, so it reads high and is a diagnostic
     only (on LiH it is ~1.5x lin). On build walkers the update interpolates the
     sampled local energies, so lin/fd there are in-sample quantities.
  4. Directions: "update" (the applied step), "fresh" (this step's new-sample part,
     phi_new - beta * phi), "momentum" (the carried phi), "random" (a fixed random
     direction, the baseline for a typical tangent function), and for SS-SPRING
     "probe_phi" / "probe_err" (the probe's momentum and its error z - x*).
  5. Repeat for --nrep independent walker blocks; save per-repeat numerators and
     denominators to <out>/<run>_<label>_e<epoch>.npz and print a summary.

READING IT. h = pooled ratio over repeats (sum of numerators / sum of denominators),
+- the standard error of the per-repeat ratios.
  - h_update(held, lin) is the headline (linc is what survives the run's clipping).
    eta2 = eta_applied * h is the Kaczmarz++ step the
    probe should have used; the probe used probe_lr. ratio = eta2 / probe_lr is the
    factor by which the probe's step is off.
  - The hypothesis needs h to be clearly larger on stretched N2 than on N2_eq / CO
    (same eta, same beta ~0.996, and only stretched N2 diverges). If h is the same
    across systems, a single measured scale cannot separate them and the
    curvature-matched probe step is dead.
  - gen = var(f) on held walkers / on build walkers for the update: how much of the
    in-sample move survives on fresh walkers.

Supported optimizers: same_sampled_spring_unified and spring (constant mu). Checkpoint
file K.npz holds the state at the START of epoch K-1.

Usage (Savio GPU node; slurm/i1_energy_scale.sbatch runs one checkpoint per task):
    python slurm/i1_energy_scale.py --logdir <logdir> --ckpts 10000.npz
    python slurm/i1_energy_scale.py --logdir <dense replay logdir> --offsets 500,50
    python slurm/i1_energy_scale.py --summary <out dir>
"""

import argparse
import glob
import os

import numpy as np

USER = os.environ.get("USER", "")
DEFAULT_OUT = f"/global/scratch/users/{USER}/vmcnet_logs/phase_i/i1_energy_scale"

ESTIMATORS = ("lin", "linc", "fd", "fdc", "dir")
BLOCKS = ("build", "held")


def _cov(a, b, mask):
    a, b = a[mask], b[mask]
    return float(np.mean((a - a.mean()) * (b - b.mean())))


def reduce_block(f, half_grad_sq, lf, e_raw, e_clip, e_raw_new=None, e_clip_new=None):
    """Numerators and the shared denominator of every estimator on one walker block.

    Each estimator is numerator / var_f. Walkers with a non-finite entry in any input
    are dropped from all of them.
    """
    ok = np.isfinite(f) & np.isfinite(half_grad_sq) & np.isfinite(lf)
    ok &= np.isfinite(e_raw) & np.isfinite(e_clip)
    if e_raw_new is not None:
        ok &= np.isfinite(e_raw_new) & np.isfinite(e_clip_new)
    inside = e_raw == e_clip  # local energy inside the clipping window
    out = {
        "var_f": _cov(f, f, ok),
        "dir": float(np.mean(half_grad_sq[ok])),
        "lin": _cov(f, lf, ok),
        "linc": _cov(f, np.where(inside, lf, 0.0), ok),
        "fd": np.nan,
        "fdc": np.nan,
        "frac_clipped": float(1.0 - np.mean(inside[ok])),
        "n_dropped": int(np.sum(~ok)),
    }
    if e_raw_new is not None:
        out["fd"] = _cov(f, e_raw_new - e_raw, ok)
        out["fdc"] = _cov(f, e_clip_new - e_clip, ok)
    return out


def get_main_update_fn(config, log_psi_apply):
    """(centered_local_energies, params, positions, opt_state) -> update pieces.

    Returns a function giving (phi_prev, phi_new, eta, beta), where the run's
    unconstrained update is -eta * phi_new, plus the names of the extra directions the
    optimizer state supplies and a function extracting them.
    """
    import jax
    import jax.numpy as jnp

    from vmcnet.updates import parse_optimizer_config
    from vmcnet.updates import same_sampled_spring_unified as ssu
    from vmcnet.updates.spring import get_spring_step

    opt_type = config.vmc.optimizer_type
    opt_cfg = config.vmc.optimizer[opt_type]
    lr_schedule = parse_optimizer_config._get_learning_rate_schedule(opt_cfg)

    if opt_type == "same_sampled_spring_unified":
        probe_lr = (
            float(opt_cfg.learning_rate)
            if opt_cfg.probe_lr < 0
            else float(opt_cfg.probe_lr)
        )
        adaptive_eta = bool(opt_cfg.adaptive_eta)
        step_fn = ssu.get_same_sampled_spring_unified_step(
            log_psi_apply,
            lr_schedule,
            opt_cfg.damping,
            opt_cfg.probe_damping,
            int(opt_cfg.lb_window),
            probe_lr,
            adaptive_eta,
            bool(opt_cfg.adaptive_probe),
        )
        base_lr = float(lr_schedule(jnp.array(0)))

        def main_update(centered, params, positions, state):
            updates, _ = step_fn(centered, params, positions, state)
            eta = ssu._adaptive_eta_main(
                lr_schedule(state.step), base_lr, state.beta, adaptive_eta
            )
            phi_new = jax.tree_util.tree_map(lambda u: -u / eta, updates)
            return state.phi, phi_new, jnp.asarray(eta), state.beta

        def extra_directions(state):
            return {
                "probe_phi": state.phi_probe,
                "probe_err": jax.tree_util.tree_map(
                    lambda z, xs: z - xs, state.z_probe, state.x_star
                ),
            }

        def unwrap(opt):
            return opt.core if hasattr(opt, "core") else opt

        return main_update, extra_directions, unwrap, probe_lr

    if opt_type == "spring":
        mu = float(opt_cfg.mu)
        spring_step = get_spring_step(log_psi_apply, opt_cfg.damping, mu)

        def main_update(centered, params, positions, state):
            phi_prev = state[0].trace
            phi_new = spring_step(centered, params, phi_prev, positions)
            eta = jnp.asarray(lr_schedule(state[1].count), dtype=jnp.float32)
            return phi_prev, phi_new, eta, jnp.asarray(mu, dtype=jnp.float32)

        return main_update, (lambda state: {}), (lambda opt: opt), float("nan")

    raise SystemExit(
        f"optimizer_type {opt_type!r} is not supported "
        "(same_sampled_spring_unified, spring)"
    )


def run_checkpoint(logdir, label, path, event, args):
    import jax
    import jax.numpy as jnp

    import vmcnet.models as models
    import vmcnet.physics as physics
    import vmcnet.utils as utils
    from vmcnet.train import runners
    from vmcnet.updates import energy_scale
    from vmcnet.updates import same_sampled_spring_unified as ssu
    from vmcnet.utils.pytree_helpers import tree_inner_product

    tree_map = jax.tree_util.tree_map

    config = utils.io.load_config_dict(logdir, "config.json")
    dtype = runners._get_dtype(config)
    opt_type = config.vmc.optimizer_type
    opt_cfg = config.vmc.optimizer[opt_type]

    directory, name = os.path.split(path)
    ck_epoch, data, params, opt, _ = utils.io.reload_vmc_state(directory, name)
    if np.asarray(data["walker_data"]["position"]).ndim == 4:  # saved per device
        data = tree_map(lambda x: np.asarray(x)[0], data)
    data = tree_map(jnp.asarray, data)
    params = tree_map(jnp.asarray, params)

    ion_pos, ion_charges, nelec = runners._get_electron_ion_config_as_arrays(
        config, dtype=dtype
    )
    slog_psi = models.construct.get_model_from_config(
        config.model, nelec, ion_pos, ion_charges, dtype=dtype
    )
    log_psi_apply = models.construct.slog_psi_to_log_psi_apply(slog_psi.apply)
    _, walker_fn = runners._get_mcmc_fns(config.vmc, log_psi_apply, apply_pmap=False)
    local_energy_fn = runners._assemble_mol_local_energy_fn(
        ion_pos,
        ion_charges,
        config.problem.ei_softening,
        config.problem.ee_softening,
        log_psi_apply,
    )
    clipping_fn = runners._get_clipping_fn(config.vmc)
    nan_safe = bool(config.vmc.nan_safe)

    main_update, extra_directions, unwrap, probe_lr = get_main_update_fn(
        config, log_psi_apply
    )
    state = tree_map(jnp.asarray, unwrap(opt))
    random_dir = ssu._draw_unit_norm_like(jax.random.PRNGKey(args.seed), params)
    constrain = bool(opt_cfg.constrain_norm)
    norm_constraint = float(opt_cfg.norm_constraint)
    batch = args.batch_size if args.batch_size > 0 else None
    names = ("update", "fresh", "momentum", "random") + tuple(extra_directions(state))

    def energies(p, positions):
        # Chunked like the derivatives: all 1000 walkers at once OOMs a 2080 Ti on
        # 14-electron systems (8 GB allocation, job 43378372).
        raw = energy_scale._map_over_walkers(
            lambda x: local_energy_fn(p, x), positions, batch
        )
        energy, clipped, stats = physics.core.get_clipped_energies_and_stats(
            raw, positions.shape[0], clipping_fn, nan_safe
        )
        return raw, clipped, energy, stats["variance"]

    @jax.jit
    def measure(params, state, pos_build, pos_held):
        n = pos_build.shape[0]
        raw_b, clip_b, energy, variance = energies(params, pos_build)
        phi_prev, phi_new, eta, beta = main_update(
            clip_b - energy, params, pos_build, state
        )
        updates = tree_map(lambda x: -eta * x, phi_new)
        sq_norm = tree_inner_product(updates, updates)
        cap = (
            jnp.minimum(jnp.sqrt(norm_constraint / sq_norm), 1.0) if constrain else 1.0
        )
        applied = tree_map(lambda x: cap * x, updates)

        directions = {
            "update": applied,
            "fresh": tree_map(lambda new, old: new - beta * old, phi_new, phi_prev),
            "momentum": phi_prev,
            "random": random_dir,
        }
        directions.update(extra_directions(state))
        assert tuple(directions) == names
        stacked = tree_map(lambda *a: jnp.stack(a), *[directions[k] for k in names])

        pos_all = jnp.concatenate([pos_build, pos_held])

        def one_direction(u):
            f, half_grad_sq = energy_scale.tangent_values_and_dirichlet(
                log_psi_apply, params, u, pos_all, batch
            )
            lf = energy_scale.generator_on_tangent(
                local_energy_fn, params, u, pos_all, batch
            )
            return jnp.stack([f, half_grad_sq, lf])

        # lax.map, not vmap: one direction's derivative graphs live at a time.
        per_dir = jax.lax.map(one_direction, stacked)  # (ndir, 3, 2n)

        raw_h, clip_h, _, _ = energies(params, pos_held)
        new_params = tree_map(lambda p, d: p + d, params, applied)
        raw_b_new, clip_b_new, _, _ = energies(new_params, pos_build)
        raw_h_new, clip_h_new, _, _ = energies(new_params, pos_held)

        scalars = jnp.stack(
            [energy, variance, eta, beta, jnp.asarray(cap, eta.dtype), sq_norm]
        )
        local_e = jnp.stack(
            [raw_b, clip_b, raw_b_new, clip_b_new, raw_h, clip_h, raw_h_new, clip_h_new]
        )
        return per_dir.reshape(len(names), 3, 2, n), local_e, scalars

    positions = data["walker_data"]["position"]
    run_name = os.path.basename(os.path.normpath(logdir))
    print(
        f"\n=== {run_name} {label}: {os.path.basename(path)} (epoch {ck_epoch}), "
        f"{opt_type}, {positions.shape[0]} walkers, {args.nrep} repeats, "
        f"{args.decorr} MCMC blocks between walker sets",
        flush=True,
    )

    key = jax.random.PRNGKey(args.seed + 1)
    rows, scal = [], []
    for rep in range(args.nrep):
        for _ in range(args.decorr):
            _, data, key = walker_fn(params, data, key)
        pos_build = data["walker_data"]["position"]
        for _ in range(args.decorr):
            _, data, key = walker_fn(params, data, key)
        pos_held = data["walker_data"]["position"]

        per_dir, local_e, scalars = measure(params, state, pos_build, pos_held)
        per_dir, local_e = np.asarray(per_dir, np.float64), np.asarray(local_e)
        local_e = local_e.astype(np.float64)
        scal.append(np.asarray(scalars, np.float64))
        row = {}
        for d, dname in enumerate(names):
            for b, bname in enumerate(BLOCKS):
                e = local_e[4 * b : 4 * b + 4]
                fd = (e[2], e[3]) if dname == "update" else (None, None)
                row[(dname, bname)] = reduce_block(
                    per_dir[d, 0, b],
                    per_dir[d, 1, b],
                    per_dir[d, 2, b],
                    e[0],
                    e[1],
                    *fd,
                )
        rows.append(row)
        h = row[("update", "held")]
        print(
            f"  rep {rep}: E {scal[-1][0]:.4f}  var {scal[-1][1]:.3f}  "
            f"cap {scal[-1][4]:.3f}  h_update(held) lin {h['lin'] / h['var_f']:.3f}  "
            f"fd {h['fd'] / h['var_f']:.3f}  fdc {h['fdc'] / h['var_f']:.3f}",
            flush=True,
        )

    scal = np.array(scal)
    save = {
        "names": np.array(names),
        "epoch": ck_epoch,
        "event": -1 if event is None else event,
        "label": label,
        "logdir": logdir,
        "run": run_name,
        "opt_type": opt_type,
        "probe_lr": probe_lr,
        "energy": scal[:, 0],
        "variance": scal[:, 1],
        "eta": scal[:, 2],
        "beta": scal[:, 3],
        "cap": scal[:, 4],
        "update_sq_norm_preclip": scal[:, 5],
    }
    for dname in names:
        for bname in BLOCKS:
            for k in rows[0][(dname, bname)]:
                save[f"{dname}/{bname}/{k}"] = np.array(
                    [r[(dname, bname)][k] for r in rows]
                )
    os.makedirs(args.out, exist_ok=True)
    out_path = os.path.join(args.out, f"{run_name}_{label}_e{ck_epoch}.npz")
    np.savez(out_path, **save)
    print(f"  saved {out_path}")
    summarize([out_path])


def pooled(d, dname, bname, est):
    """(pooled ratio, s.e. of the per-repeat ratios) for one estimator."""
    num, den = d[f"{dname}/{bname}/{est}"], d[f"{dname}/{bname}/var_f"]
    ok = np.isfinite(num) & np.isfinite(den) & (den > 0)
    if not ok.any():
        return np.nan, np.nan
    ratios = num[ok] / den[ok]
    se = np.std(ratios, ddof=1) / np.sqrt(ok.sum()) if ok.sum() > 1 else np.nan
    return float(num[ok].sum() / den[ok].sum()), float(se)


def _pm(pair, width=15):
    v, se = pair
    if not np.isfinite(v):
        return f"{'-':>{width}}"
    return f"{f'{v:.3g}+-{se:.2g}':>{width}}"


def summarize(paths):
    for path in sorted(paths):
        d = np.load(path, allow_pickle=False)
        names = [str(x) for x in d["names"]]
        eta, cap, beta = map(float, (d["eta"][0], d["cap"].mean(), d["beta"][0]))
        probe_lr = float(d["probe_lr"])
        event = int(d["event"])
        where = f"epoch {int(d['epoch'])}" + (f" (event {event})" if event >= 0 else "")
        print(
            f"\n--- {str(d['run'])} [{str(d['label'])}] {where}, {str(d['opt_type'])}:"
            f" E {d['energy'].mean():.4f}, var {d['variance'].mean():.3f}, "
            f"eta {eta:.3g}, cap {cap:.3f}, beta {beta:.5f}, probe_lr {probe_lr:.3g}"
        )
        print(
            f"{'direction':>10} {'block':>6}" + "".join(f"{e:>15}" for e in ESTIMATORS)
        )
        for dname in names:
            for bname in BLOCKS:
                cells = "".join(_pm(pooled(d, dname, bname, e)) for e in ESTIMATORS)
                print(f"{dname:>10} {bname:>6}{cells}")
        h, h_se = pooled(d, "update", "held", "lin")
        gen = d["update/held/var_f"].sum() / d["update/build/var_f"].sum()
        eta2 = eta * cap * h
        line = (
            f"    h_update(held, lin) = {h:.3g} +- {h_se:.2g} Ha  ->  eta1 = 1/h = "
            f"{1 / h:.3g},  eta2 = eta*cap*h = {eta2:.3g}"
        )
        if np.isfinite(probe_lr):
            line += f"  ({eta2 / probe_lr:.3g}x the probe's step)"
        print(line)
        print(
            f"    (1-beta)/eta2 = {(1 - beta) / eta2:.3g};  gen = var_f held/build = "
            f"{gen:.3g};  clipped walkers {d['update/held/frac_clipped'].mean():.3%}"
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--logdir", help="run logdir (config.json + checkpoints/)")
    ap.add_argument("--ckpts", default="", help="explicit checkpoint files (comma)")
    ap.add_argument(
        "--offsets", default="", help="epochs before the run's first event (comma)"
    )
    ap.add_argument("--snapshot-index", type=int, default=-1, help="-1 = all")
    ap.add_argument("--list", action="store_true", help="print snapshots and exit")
    ap.add_argument("--nrep", type=int, default=8, help="independent walker blocks")
    ap.add_argument("--decorr", type=int, default=3, help="MCMC blocks between sets")
    ap.add_argument("--batch-size", type=int, default=250, help="walker chunk; 0=all")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--summary", default=None, help="summarize the .npz in this dir")
    args = ap.parse_args()

    if args.summary:
        paths = glob.glob(os.path.join(args.summary, "*.npz"))
        if not paths:
            raise SystemExit(f"no .npz in {args.summary}")
        summarize(paths)
        return
    if not args.logdir:
        ap.error("--logdir is required unless --summary is given")
    ckpts = [x.strip() for x in args.ckpts.split(",") if x.strip()]
    offsets = [int(x) for x in args.offsets.split(",") if x.strip()]
    if not ckpts and not offsets:
        ap.error("give --ckpts or --offsets")

    from h1_frozen_probe import pick_snapshots

    snaps, event = pick_snapshots(args.logdir, offsets, ckpts)
    print(f"{args.logdir}: first event {event}")
    for i, (label, e, path) in enumerate(snaps):
        print(f"  [{i}] {label:>11}  epoch {e:6d}  {os.path.basename(path)}")
    if args.list:
        return
    if args.snapshot_index >= 0:
        if args.snapshot_index >= len(snaps):
            print(f"snapshot index {args.snapshot_index} out of range; nothing to do")
            return
        snaps = [snaps[args.snapshot_index]]
    for label, _, path in snaps:
        run_checkpoint(args.logdir, label, path, event, args)


if __name__ == "__main__":
    main()
