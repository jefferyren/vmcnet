"""Export a frozen VMC linear system as a small dense matrix for the adaSPRING toy notebook.

At a checkpoint (theta frozen) this collects the per-walker gradient rows of log|psi|
from --nblocks MCMC blocks of the run's own walkers (M = nblocks * nchains rows of
740,720 parameters on N2-4.0), and writes them in an orthonormal basis of their span:

    rows R (M x P)  =  A_c Q^T,   A_c = U sqrt(L)  (M x M),   R R^T = U L U^T  (float64)

Every SPRING / Kaczmarz++ iterate starts at 0 and moves only along A^T(.), so it stays
in span(R); in the coordinates A_c the iteration is identical (exact arithmetic), at
M instead of P columns. A_c holds the UNcentred rows (the mean gradient is part of the
span); the notebook centres them, as vmcnet's apply_A does.

Blocks are --gap MCMC moves apart (consecutive walker sets share every rejected walker
exactly, i.e. duplicate rows). The Gram is accumulated in float64 from float32 rows,
so A_c is the true operator, not the module's float32 centre-after Gram.

Usage (Savio GPU node, from the repo root; slurm/h1_export_system.sbatch runs it):
    python slurm/h1_export_system.py --logdir <replay logdir> --ckpts 13800.npz,14300.npz
13800.npz = H1 event-500 (epoch 13799), 14300.npz = event-20 (14299), 10000.npz = healthy.
Output: <out>/<run>_e<epoch>_M<M>.npz, ~8 M^2 bytes (128 MB at M = 4000).
"""

import argparse
import glob
import os

USER = os.environ.get("USER", "")
DEFAULT_LOGDIR = (
    f"/global/scratch/users/{USER}/vmcnet_logs/phase_h/h1_dense_replay/"
    "h1_N2_4.0_e14s0_dense"
)
DEFAULT_OUT = f"/global/scratch/users/{USER}/vmcnet_logs/phase_h/h1_system"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--logdir", default=DEFAULT_LOGDIR, help="H1 replay logdir")
    ap.add_argument("--ckpts", default="13800.npz,14300.npz")
    ap.add_argument("--nblocks", type=int, default=4, help="MCMC blocks (M = nblocks*N)")
    ap.add_argument("--gap", type=int, default=10, help="MCMC moves between blocks")
    ap.add_argument("--seed", type=int, default=0, help="H1 used 0 (walker key = seed+1)")
    ap.add_argument("--chunk", type=int, default=20, help="walkers per gradient batch")
    ap.add_argument("--block", type=int, default=20000, help="params per Gram block")
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args()

    import jax
    import numpy as np
    from jax.flatten_util import ravel_pytree

    import vmcnet.models as models
    import vmcnet.utils as utils
    from vmcnet.train import runners

    config = utils.io.load_config_dict(args.logdir, "config.json")
    dtype = runners._get_dtype(config)
    ion_pos, ion_charges, nelec = runners._get_electron_ion_config_as_arrays(
        config, dtype=dtype
    )
    slog_psi = models.construct.get_model_from_config(
        config.model, nelec, ion_pos, ion_charges, dtype=dtype
    )
    log_psi_apply = models.construct.slog_psi_to_log_psi_apply(slog_psi.apply)
    _, walker_fn = runners._get_mcmc_fns(config.vmc, log_psi_apply, apply_pmap=False)
    grad_rows = jax.jit(
        jax.vmap(
            lambda x, p_: ravel_pytree(
                jax.grad(lambda q: log_psi_apply(q, x[None])[0])(p_)
            )[0],
            in_axes=(0, None),
        )
    )

    os.makedirs(args.out, exist_ok=True)
    run_name = os.path.basename(os.path.normpath(args.logdir))
    for name in [c.strip() for c in args.ckpts.split(",") if c.strip()]:
        hits = glob.glob(os.path.join(args.logdir, "checkpoints*", name))
        if not hits:
            raise SystemExit(f"{name} not found under {args.logdir}/checkpoints*")
        directory, fname = os.path.split(hits[0])
        epoch, data, params, opt, _ = utils.io.reload_vmc_state(directory, fname)
        core = opt.core if hasattr(opt, "core") else opt
        if np.asarray(data["walker_data"]["position"]).ndim == 4:  # saved per device
            data = jax.tree_util.tree_map(lambda x: np.asarray(x)[0], data)
        data = jax.tree_util.tree_map(jax.numpy.asarray, data)
        params = jax.tree_util.tree_map(jax.numpy.asarray, params)
        nparams = ravel_pytree(params)[0].size
        n = data["walker_data"]["position"].shape[0]
        M = args.nblocks * n
        print(f"\n=== {run_name} {name}: epoch {epoch}, {nparams} params, M = {M}",
              flush=True)

        R = np.empty((M, nparams), np.float32)
        key = jax.random.PRNGKey(args.seed + 1)
        for b in range(args.nblocks):
            for _ in range(args.gap):
                acc, data, key = walker_fn(params, data, key)
            pos = data["walker_data"]["position"]
            R[b * n : (b + 1) * n] = np.concatenate(
                [np.asarray(grad_rows(pos[i : i + args.chunk], params))
                 for i in range(0, n, args.chunk)]
            )
            print(f"  block {b}: accept {float(acc):.3f}", flush=True)

        K = np.zeros((M, M), np.float64)
        for k in range(0, nparams, args.block):
            blk = R[:, k : k + args.block].astype(np.float64)
            K += blk @ blk.T
        mean = R.mean(axis=0, dtype=np.float64)
        del R
        L, U = np.linalg.eigh(K)
        A_c = U * np.sqrt(np.maximum(L, 0.0))

        Ac_cen = A_c - A_c.mean(axis=0)
        trace_c = float(np.sum(Ac_cen**2)) / M
        out = os.path.join(args.out, f"{run_name}_e{epoch}_M{M}.npz")
        np.savez(
            out,
            A=A_c,
            block=np.repeat(np.arange(args.nblocks), n),
            nchains=n,
            nparams=nparams,
            epoch=epoch,
            run_beta=float(core.beta),
            mean_ratio=float(mean @ mean) / trace_c,
            K_min_eig=float(L.min()),
        )
        print(f"  mean/trace {float(mean @ mean) / trace_c:.3g}  rank-deficit "
              f"{int(np.sum(L < 1e-10 * L.max()))}  -> {out}", flush=True)


if __name__ == "__main__":
    main()
