"""Dump the frozen system's Gram matrices at H1 snapshots, for offline analysis.

THE QUESTION. H1's frozen Kaczmarz++ probe contracts at the healthy snapshot (e14s0
epoch 9999, g = 0.998 = 1 - probe_lr at every beta) and diverges from event-500 on
(epoch 13799, g ~ 1.045, nearly independent of beta). In exact arithmetic the probe's
operator P = A^T (T+ + lam)^-1 A is a contraction and the frozen probe cannot diverge
at probe_lr 0.002; growth that ignores beta needs P to over-project (eigenvalue > ~2).
The module builds T from the UNcentred NTK and centres it afterwards (no F4d on
master), so T differs from the true centred A A^T by float32 cancellation error.

WHAT THIS SCRIPT SAVES, per snapshot and per MCMC block (the frozen probe's walker
sequence: theta fixed, one walker_fn move per block, the H1 seed):
  T_module      the module's T (nt kernel, float32, centred after, + 1/N), as the probe
                saw it; its eigh is what the probe inverts
  T_true        the reference: float64 centre-first Gram from explicit gradient rows
                (+ 1/N), i.e. the true centred A A^T of these walkers
  T_rows_after  float32 rows, centred after the product (host sgemm), for comparison
  mean_sq, trace_centred   ||mean row||^2 and tr(centred Gram); their ratio is
                diag_mean_jac_sq_over_trace
  P_eigs        spectrum of the probe's operator P = A^T S A, S = (T_module clipped +
                lam)^-1 (exact arithmetic: all in [0, 1); > 2 = over-projection)
  P_dirs        the top --ndirs eigenvectors of P in PARAMETER space (unit, float32).
                Walkers differ between blocks, so only parameter-space directions can
                be compared: a frozen probe can only grow if the over-projected
                direction persists across blocks (|<d_b, d_b'>| near 1). A toy with
                isotropic fresh rows over-projects too (max ~7.5) but in a new random
                direction every step, and it does not diverge.

Usage (Savio GPU node, from the repo root; slurm/h1_gram_dump.sbatch runs it):
    python slurm/h1_gram_dump.py --logdir <replay logdir> --ckpts 10000.npz,13800.npz
Checkpoint K.npz holds the start of epoch K-1, so 10000.npz is H1's "healthy" (9999)
and 13800.npz its "event-500" (13799).
"""

import argparse
import glob
import os

USER = os.environ.get("USER", "")
DEFAULT_LOGDIR = (
    f"/global/scratch/users/{USER}/vmcnet_logs/phase_h/h1_dense_replay/"
    "h1_N2_4.0_e14s0_dense"
)
DEFAULT_OUT = f"/global/scratch/users/{USER}/vmcnet_logs/phase_h/h1_gram_dump"


def find_ckpt(logdir, name):
    hits = glob.glob(os.path.join(logdir, "checkpoints*", name))
    if not hits:
        raise SystemExit(f"{name} not found under {logdir}/checkpoints*")
    return hits[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--logdir", default=DEFAULT_LOGDIR, help="H1 replay logdir")
    ap.add_argument("--ckpts", default="10000.npz,13800.npz")
    ap.add_argument("--nblocks", type=int, default=5, help="MCMC blocks per snapshot")
    ap.add_argument("--seed", type=int, default=0, help="H1 used 0 (walker key = seed+1)")
    ap.add_argument("--chunk", type=int, default=20, help="walkers per gradient batch")
    ap.add_argument("--block", type=int, default=20000, help="params per Gram block")
    ap.add_argument("--ndirs", type=int, default=5, help="top P directions to save")
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args()

    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.flatten_util import ravel_pytree

    import vmcnet.models as models
    import vmcnet.utils as utils
    from vmcnet.train import runners

    import neural_tangents as nt  # after vmcnet, see the SS-SPRING unit tests

    config = utils.io.load_config_dict(args.logdir, "config.json")
    dtype = runners._get_dtype(config)
    damping = float(config.vmc.optimizer.same_sampled_spring_unified.probe_damping)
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
    def module_gram(params, pos):
        # Line for line ssu._build_operators' T.
        m = pos.shape[0]
        t = kernel_fn(pos, pos, "ntk", params) / m
        t = t - jnp.mean(t, axis=0, keepdims=True)
        t = t - jnp.mean(t, axis=1, keepdims=True)
        t = t + jnp.ones((m, 1)) @ jnp.ones((1, m)) / m
        return (t + t.T) / 2

    os.makedirs(args.out, exist_ok=True)
    run_name = os.path.basename(os.path.normpath(args.logdir))
    for name in [c.strip() for c in args.ckpts.split(",") if c.strip()]:
        directory, fname = os.path.split(find_ckpt(args.logdir, name))
        epoch, data, params, _, _ = utils.io.reload_vmc_state(directory, fname)
        if np.asarray(data["walker_data"]["position"]).ndim == 4:  # saved per device
            data = jax.tree_util.tree_map(lambda x: np.asarray(x)[0], data)
        data = jax.tree_util.tree_map(jnp.asarray, data)
        params = jax.tree_util.tree_map(jnp.asarray, params)
        flat0, unravel = ravel_pytree(params)
        print(f"\n=== {run_name} {name}: epoch {epoch}, {flat0.size} params", flush=True)

        grad_rows = jax.jit(
            jax.vmap(
                lambda x, p_: ravel_pytree(
                    jax.grad(lambda q: log_psi_apply(q, x[None])[0])(p_)
                )[0],
                in_axes=(0, None),
            )
        )

        key = jax.random.PRNGKey(args.seed + 1)
        prev = None
        for b in range(args.nblocks):
            acc, data, key = walker_fn(params, data, key)
            pos = data["walker_data"]["position"]
            n = pos.shape[0]
            t_mod = np.asarray(module_gram(params, pos))

            rows = np.concatenate(
                [
                    np.asarray(grad_rows(pos[i : i + args.chunk], params))
                    for i in range(0, n, args.chunk)
                ]
            )
            mean64 = rows.mean(axis=0, dtype=np.float64)
            t_true = np.zeros((n, n), np.float64)
            t_after = np.zeros((n, n), np.float32)
            for k in range(0, rows.shape[1], args.block):
                blk = rows[:, k : k + args.block]
                c = blk.astype(np.float64) - mean64[k : k + args.block]
                t_true += c @ c.T
                t_after += blk @ blk.T
            gram_c = t_true / n  # true centred A A^T (A = centred rows / sqrt(n))
            t_true = gram_c + 1.0 / n
            t_after = t_after - t_after.mean(axis=0, keepdims=True)
            t_after = t_after - t_after.mean(axis=1, keepdims=True)
            t_after = t_after / np.float32(n) + np.float32(1.0 / n)
            mean_sq = float(mean64 @ mean64)
            trace_c = float(np.trace(gram_c))

            # The probe's operator P = A^T S A, S = (T_module clipped + lam)^-1. Its
            # nonzero spectrum is that of S^1/2 A A^T S^1/2, and the eigenvector for
            # eigenvalue mu_k is A^T S^1/2 u_k: a direction in parameter space, so it
            # can be compared across blocks (different walkers) and snapshots.
            w, U = np.linalg.eigh(t_mod.astype(np.float64))
            s_half = (U * (1.0 / np.sqrt(np.maximum(w, 0.0) + damping))) @ U.T
            p_eigs, p_vecs = np.linalg.eigh(s_half @ gram_c @ s_half)
            coef = s_half @ p_vecs[:, -args.ndirs :] / np.sqrt(n)  # (n, ndirs)
            dirs = np.zeros((rows.shape[1], coef.shape[1]), np.float64)
            for k in range(0, rows.shape[1], args.block):
                c = rows[:, k : k + args.block].astype(np.float64)
                dirs[k : k + args.block] = (c - mean64[k : k + args.block]).T @ coef
            del rows
            dirs /= np.linalg.norm(dirs, axis=0, keepdims=True)
            out = os.path.join(args.out, f"{run_name}_e{epoch}_b{b}.npz")
            np.savez(
                out,
                T_module=t_mod,
                T_true=t_true,
                T_rows_after=t_after,
                P_eigs=p_eigs,
                P_dirs=dirs.astype(np.float32),  # unit, columns = top ndirs, ascending
                P_dirs_eigs=p_eigs[-args.ndirs :],
                mean_sq=mean_sq,
                trace_centred=trace_c,
                damping=damping,
                epoch=epoch,
                block=b,
                accept=float(acc),
                nparams=flat0.size,
            )
            # Persistence: overlap of this block's top P direction with the previous
            # block's top-ndirs subspace (1 = same direction, ~1/sqrt(nparams) = random).
            overlap = (
                float(np.linalg.norm(prev.T @ dirs[:, -1])) if prev is not None else np.nan
            )
            prev = dirs
            print(
                f"  block {b}: accept {float(acc):.3f}  mean/trace {mean_sq / trace_c:.3g}"
                f"  module min eig {w.min():.3g}  true min eig "
                f"{np.linalg.eigvalsh(t_true).min():.3g}  P eig max {p_eigs.max():.4g}"
                f"  #P>2 {int((p_eigs > 2).sum())}  top-dir overlap w/ prev {overlap:.3f}"
                f"  -> {os.path.basename(out)}",
                flush=True,
            )


if __name__ == "__main__":
    main()
