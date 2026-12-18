#!/bin/bash
# Export H1's frozen event-500 (13800.npz) and event-20 (14300.npz) systems as M x M
# matrices for the adaSPRING toy notebook (load_problem_vmc). Plan: docstring of
# slurm/h1_export_system.py.
#
# MEMORY. M = 4000 float32 gradient rows of 740,720 params = 11.9 GB host RAM, plus a
# 128 MB float64 Gram; hence -c 8. Output 128 MB per snapshot.
#
# Submit from the vmcnet repo root:
#     sbatch slurm/h1_export_system.sbatch
#
#SBATCH --job-name=h1-export
#SBATCH --account=co_esmath
#SBATCH --partition=savio3_gpu
#SBATCH --qos=esmath_gpu3_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:GTX2080TI:1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --exclude=n0135.savio3

set -eo pipefail
export PATH="/global/scratch/users/$USER/envs/vmcnet/bin:$PATH"
set -u

cd "$SLURM_SUBMIT_DIR"
LOGDIR="/global/scratch/users/$USER/vmcnet_logs/phase_h/h1_dense_replay/h1_N2_4.0_e14s0_dense"
OUT="/global/scratch/users/$USER/vmcnet_logs/phase_h/h1_system"
mkdir -p "$OUT"

python -c "import jax; print('jax devices:', jax.devices())"
echo "H1 system export  $(date -Is)"
python slurm/h1_export_system.py --logdir "$LOGDIR" --ckpts 13800.npz,14300.npz \
  --nblocks 4 --gap 10 --out "$OUT"
echo "H1 system export done $(date -Is)"
