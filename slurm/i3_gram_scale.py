"""I3: how large is the sampled Gram matrix, and what makes it large, across systems?

WHY. I2 (slurm/i2_probe_step_calibration.sbatch) froze three healthy epoch-10000
SS-SPRING runs and, as a by-product, recorded the Gram spectrum. The largest eigenvalue
of T = O O^T / N was ~3,660 on N2 at 4.0 Bohr against 422 (N2_eq) and 464 (CO), and its
most negative (float32-error) eigenvalue was -0.008 against -0.001 and -0.002, with the
same 1e-3 damping on all three. Stretched N2 is the cell that diverges. That is one
checkpoint per system. This script measures the same quantities, and where the scale
comes from, at every geometry whose divergence rate is already known (the N2, CO and C2
stretch scans), so the Gram scale can be tested as a discriminator.

WHAT IT DOES, for each checkpoint (theta frozen; no local energies, no optimizer
state, so any optimizer's checkpoint works):
  for --nblocks MCMC blocks of the run's own walker_fn, build the module's Gram
  exactly as SS-SPRING/SPRING do (uncentred neural-tangents kernel / N, centred
  afterwards, plus the constant mode, symmetrised, float32 eigh) and record
    - the full eigenvalue spectrum: max, min, trace, how many lie below the damping;
    - the top eigenvector's localisation over walkers: its largest squared weight and
      its participation ratio 1 / (N sum v_i^4), which is ~1/N if one walker carries
      the top eigenvalue and O(1) if it is a collective direction;
    - the per-walker centred row norms |O_i - mean O|^2: max / median and the share of
      the trace carried by the top 1% of walkers (heavy-tailed Jacobian rows);
    - (mean / spread)^2 of the Jacobian, |mean O|^2 / mean |O_i - mean O|^2, the size
      of the term that centring-after cancels in float32;
    - log|psi| of every walker, so a large row can be checked against a small
      amplitude (a walker near a node).

READING IT.
  - gram_max by geometry against the known divergence pattern (SS-SPRING fails on N2
    from 3.2 Bohr and on every seed by 3.6-4.0; C2 never; CO rarely, at 3.88-4.31): if
    gram_max is high exactly where runs fail, the Gram scale is a discriminator; if
    C2 at 4.66 is as high as N2 at 4.0, it is not.
  - WHERE the scale comes from decides the lever. Top eigenvector on a handful of
    walkers and a heavy row-norm tail -> clip or reweight per-walker Jacobian rows.
    A delocalised top eigenvector -> a collective stiff direction, i.e. the damping
    (absolute 1e-3 everywhere) is relatively weaker on that system.
  - damping / gram_max is the relative regularisation; float32 resolves a symmetric
    matrix to about 1e-7 of its scale, and the centring-after error is larger still.

Usage (Savio GPU node; slurm/i3_gram_scale.sbatch runs one logdir per task):
    python slurm/i3_gram_scale.py --logdir <logdir> --ckpts 10000.npz
    python slurm/i3_gram_scale.py --logdir <dense replay logdir> --offsets 500,50
    python slurm/i3_gram_scale.py --summary <out dir>
"""

import argparse
import glob
import os

import numpy as np

USER = os.environ.get("USER", "")
DEFAULT_OUT = f"/global/scratch/users/{USER}/vmcnet_logs/phase_i/i3_gram_scale"


def run_checkpoint(logdir, label, path, event, args):
    import jax
    import jax.numpy as jnp

    import vmcnet.models as models
    import vmcnet.utils as utils
    from vmcnet.train import runners

    import neural_tangents as nt  # after vmcnet, see the SS-SPRING unit tests

    config = utils.io.load_config_dict(logdir, "config.json")
    dtype = runners._get_dtype(config)
    opt_type = config.vmc.optimizer_type
    damping = float(config.vmc.optimizer[opt_type].damping)

    directory, name = os.path.split(path)
    ck_epoch, data, params, _, _ = utils.io.reload_vmc_state(directory, name)
    if np.asarray(data["walker_data"]["position"]).ndim == 4:  # saved per device
        data = jax.tree_util.tree_map(lambda x: np.asarray(x)[0], data)
    data = jax.tree_util.tree_map(jnp.asarray, data)
    params = jax.tree_util.tree_map(jnp.asarray, params)

    ion_pos, ion_charges, nelec = runners._get_electron_ion_config_as_arrays(
        config, dtype=dtype
    )
    slog_psi = models.construct.get_model_from_config(
        config.model, nelec, ion_pos, ion_charges, dtype=dtype
    )
    log_psi_apply = models.construct.slog_psi_to_log_psi_apply(slog_psi.apply)
    _, walker_fn = runners._get_mcmc_fns(config.vmc, log_psi_apply, apply_pmap=False)
    kernel_fn = nt.empirical_kernel_fn(log_psi_apply, vmap_axes=0, trace_axes=())

    @jax.jit
    def gram_stats(params, positions):
        n = positions.shape[0]
        ones = jnp.ones((n, 1))
        # The module's construction (same order as _build_operators / spring.py).
        k = kernel_fn(positions, positions, "ntk", params) / n
        t = k - jnp.mean(k, axis=0, keepdims=True)
        t = t - jnp.mean(t, axis=1, keepdims=True)
        t = t + ones @ ones.T / n
        t = (t + t.T) / 2
        tvals, tvecs = jnp.linalg.eigh(t)
        top = tvecs[:, -1] ** 2
        row_sq = jnp.diagonal(t) - 1.0 / n  # |O_i - mean O|^2 / n
        mean_sq = jnp.mean(k)  # |mean O|^2 / n
        return tvals, top, row_sq, mean_sq, log_psi_apply(params, positions)

    positions = data["walker_data"]["position"]
    n = positions.shape[0]
    run_name = os.path.basename(os.path.normpath(logdir))
    print(
        f"\n=== {run_name} {label}: {os.path.basename(path)} (epoch {ck_epoch}), "
        f"{opt_type}, {n} walkers, {args.nblocks} MCMC blocks, damping {damping:g}",
        flush=True,
    )

    key = jax.random.PRNGKey(args.seed + 1)
    tvals = np.zeros((args.nblocks, n))
    top = np.zeros((args.nblocks, n))
    row_sq = np.zeros((args.nblocks, n))
    log_psi = np.zeros((args.nblocks, n))
    mean_sq = np.zeros(args.nblocks)
    accept = np.zeros(args.nblocks)
    for b in range(args.nblocks):
        acc, data, key = walker_fn(params, data, key)
        out = gram_stats(params, data["walker_data"]["position"])
        tvals[b], top[b], row_sq[b], mean_sq[b], log_psi[b] = map(np.asarray, out)
        accept[b] = float(acc)

    os.makedirs(args.out, exist_ok=True)
    out_path = os.path.join(args.out, f"{run_name}_{label}_e{ck_epoch}.npz")
    np.savez(
        out_path,
        tvals=tvals,
        top_weight=top,
        row_sq=row_sq,
        mean_sq=mean_sq,
        log_psi=log_psi,
        accept=accept,
        damping=damping,
        epoch=ck_epoch,
        event=-1 if event is None else event,
        label=label,
        logdir=logdir,
        run=run_name,
        opt_type=opt_type,
    )
    print(f"  saved {out_path}")
    summarize([out_path], header=True)


def stats(d):
    """Per-checkpoint medians over MCMC blocks of the quantities in the summary."""
    tvals, top, row_sq = d["tvals"], d["top_weight"], d["row_sq"]
    n = tvals.shape[1]
    damping = float(d["damping"])
    trace = row_sq.sum(axis=1)
    sorted_rows = np.sort(row_sq, axis=1)
    k1 = max(n // 100, 1)
    # log|psi| of the walker carrying the largest row, relative to the block median.
    arg = row_sq.argmax(axis=1)
    lp = d["log_psi"]
    lp_top = lp[np.arange(len(arg)), arg] - np.median(lp, axis=1)
    med = np.median
    return {
        "gram_max": med(tvals[:, -1]),
        "gram_max_hi": np.max(tvals[:, -1]),
        "gram_min": med(tvals[:, 0]),
        "n_below": med(np.sum(tvals < damping, axis=1)),
        "trace": med(trace),
        "max_frac": med(tvals[:, -1] / trace),
        "top_w": med(top.max(axis=1)),
        "top_pr": med(1.0 / (n * np.sum(top**2, axis=1))),
        "row_ratio": med(sorted_rows[:, -1] / np.median(row_sq, axis=1)),
        "top1pct": med(sorted_rows[:, -k1:].sum(axis=1) / trace),
        "mean_sq_ratio": med(d["mean_sq"] / (trace / n)),
        "damp_rel": damping / med(tvals[:, -1]),
        "lp_top": med(lp_top),
    }


COLUMNS = [
    ("gram_max", "gram_max", "{:10.1f}"),
    ("gram_max_hi", "(worst)", "{:10.1f}"),
    ("gram_min", "gram_min", "{:10.4f}"),
    ("n_below", "n<damp", "{:7.0f}"),
    ("trace", "trace", "{:10.1f}"),
    ("max_frac", "max/tr", "{:7.3f}"),
    ("top_w", "top_w", "{:7.3f}"),
    ("top_pr", "top_PR", "{:7.3f}"),
    ("row_ratio", "row max/med", "{:12.1f}"),
    ("top1pct", "top1%", "{:7.3f}"),
    ("mean_sq_ratio", "(mean/sd)^2", "{:12.1f}"),
    ("damp_rel", "damp/max", "{:9.1e}"),
    ("lp_top", "dlogpsi", "{:8.2f}"),
]


def summarize(paths, header=True):
    if header:
        print(
            "\n    medians over MCMC blocks.\n"
            "    top_w / top_PR: largest squared weight and participation ratio of the "
            "top eigenvector over walkers.\n"
            "    row max/med and top1%: centred row norms |O_i - mean O|^2.\n"
            "    (mean/sd)^2: |mean O|^2 / mean |O_i - mean O|^2.\n"
            "    dlogpsi: log|psi| of the largest-row walker minus the block median "
            "(very negative = near a node)."
        )
        head = f"{'run [label] epoch':<46}"
        for _, title, fmt in COLUMNS:
            width = len(fmt.format(0.0))
            head += f"{title:>{max(width, len(title) + 1)}}"
        print(head)
    for path in sorted(paths):
        d = np.load(path, allow_pickle=False)
        s = stats(d)
        tag = f"{str(d['run'])} [{str(d['label'])}] {int(d['epoch'])}"
        line = f"{tag:<46}"
        for key, title, fmt in COLUMNS:
            cell = fmt.format(s[key])
            line += f"{cell:>{max(len(cell), len(title) + 1)}}"
        print(line)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--logdir", help="run logdir (config.json + checkpoints/)")
    ap.add_argument("--ckpts", default="", help="explicit checkpoint files (comma)")
    ap.add_argument(
        "--offsets", default="", help="epochs before the run's first event (comma)"
    )
    ap.add_argument("--nblocks", type=int, default=50, help="MCMC blocks per ckpt")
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
    for label, _, path in snaps:
        run_checkpoint(args.logdir, label, path, event, args)


if __name__ == "__main__":
    main()
