#!/bin/bash
# Dump the module's float32 Gram and the float64 centre-first reference at H1's healthy
# (10000.npz = epoch 9999) and event-500 (13800.npz = epoch 13799) snapshots of the
# e14s0 dense replay, 5 MCMC blocks each. Plan: docstring of slurm/h1_gram_dump.py.
#
# COST. Per block: one NTK Gram + 1000 explicit gradient rows (host RAM ~4 GB, hence
# -c 4). ~10 blocks, well under an hour. Output ~16 MB per block.
#
# Submit from the vmcnet repo root:
#     sbatch slurm/h1_gram_dump.sbatch
#
#SBATCH --job-name=h1-gram-dump
#SBATCH --account=co_esmath
#SBATCH --partition=savio3_gpu
#SBATCH --qos=esmath_gpu3_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:GTX2080TI:1
#SBATCH --cpus-per-task=4
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --exclude=n0135.savio3

set -eo pipefail
export PATH="/global/scratch/users/$USER/envs/vmcnet/bin:$PATH"
set -u

cd "$SLURM_SUBMIT_DIR"
LOGDIR="/global/scratch/users/$USER/vmcnet_logs/phase_h/h1_dense_replay/h1_N2_4.0_e14s0_dense"
OUT="/global/scratch/users/$USER/vmcnet_logs/phase_h/h1_gram_dump"
mkdir -p "$OUT"

python -c "import jax; print('jax devices:', jax.devices())"
echo "H1 Gram dump  $(date -Is)"
python slurm/h1_gram_dump.py --logdir "$LOGDIR" --ckpts 10000.npz,13800.npz \
  --nblocks 5 --out "$OUT"
echo "H1 Gram dump done $(date -Is)"
