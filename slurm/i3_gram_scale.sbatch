#!/bin/bash
# I3 -- the size of the sampled Gram matrix, and where it comes from, at every geometry
# whose SS-SPRING divergence rate is already known. Plan and reading: the docstring of
# slurm/i3_gram_scale.py.
#
# WHY. I2 found, on one epoch-10000 checkpoint per system, gram_max ~3,660 on N2 at 4.0
# Bohr against 422 (N2_eq) and 464 (CO), with the same absolute damping 1e-3. This
# checks whether that scale tracks the divergence pattern across the stretch scans, and
# whether it sits on a few walkers (heavy-tailed Jacobian rows) or in a collective
# direction.
#
# TASKS (array index), all at the epoch-10000 checkpoint unless noted:
#    0      N2_eq                 SS-SPRING  D10 s0     never diverges
#    1-4    N2_2.4/2.8/3.2/3.6    SS-SPRING  G1 s0      diverges from 3.2
#    5-7    N2_4.0                SS-SPRING  E14 s0-s2  diverges on most seeds
#    8      CO                    SS-SPRING  D10 s0     never diverges
#    9-12   CO_3.02/3.45/3.88/4.31 SS-SPRING G5 s0      rarely, at 3.88-4.31
#   13-16   C2_3.26/3.73/4.19/4.66 SS-SPRING G4 s0      never diverges
#   17      N2_4.0  SPRING 0.99   E14 s0                same system, survives
#   18      N2_4.0  PRIME-SR      E14 s0                same system, survives
#   19      N2_eq   SPRING 0.99   D10 s0
#   20      N2_4.0  H1 dense replay of E14 s0: healthy + event-2000 ... event-20
#
# COST. No local energies: per MCMC block one walker move and one Gram + eigh, about
# a training step. 50 blocks per checkpoint, ~2 min each; ~1 GPU-h in total. Memory is
# that of a training step, so this cannot hit the I1 out-of-memory.
#
# Submit from the vmcnet repo root:
#     sbatch slurm/i3_gram_scale.sbatch
# READOUT, afterwards, on the login node:
#     python slurm/i3_gram_scale.py --summary \
#         /global/scratch/users/$USER/vmcnet_logs/phase_i/i3_gram_scale
#
#SBATCH --job-name=i3-gram-scale
#SBATCH --account=co_esmath
#SBATCH --partition=savio3_gpu
#SBATCH --qos=esmath_gpu3_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:GTX2080TI:1
#SBATCH --cpus-per-task=2
#SBATCH --time=01:00:00
#SBATCH --array=0-20
#SBATCH --output=slurm-%x-%A_%a.out
#SBATCH --exclude=n0135.savio3

set -eo pipefail
export PATH="/global/scratch/users/$USER/envs/vmcnet/bin:$PATH"
set -u

cd "$SLURM_SUBMIT_DIR"
L="/global/scratch/users/$USER/vmcnet_logs"
OUT="$L/phase_i/i3_gram_scale"
mkdir -p "$OUT"

E14="$L/phase_e/e14_n2_stretched_100k"
D10="$L/phase_d/d10_hometurf_100k"
G1="$L/phase_g/g1_n2_bond_scan"
G4="$L/phase_g/g4_c2_stretch_scan"
G5="$L/phase_g/g5_co_stretch_scan"
H1="$L/phase_h/h1_dense_replay"

N2_SCAN=(N2_2.4 N2_2.8 N2_3.2 N2_3.6)
CO_SCAN=(CO_3.02 CO_3.45 CO_3.88 CO_4.31)
C2_SCAN=(C2_3.26 C2_3.73 C2_4.19 C2_4.66)

I=$SLURM_ARRAY_TASK_ID
SEL=(--ckpts 10000.npz)
case "$I" in
  0)           LOGDIR="$D10/d10_N2_eq_ssu_defaults_s0" ;;
  1|2|3|4)     LOGDIR="$G1/g1_${N2_SCAN[$((I - 1))]}_ssu_defaults_s0" ;;
  5|6|7)       LOGDIR="$E14/e14_N2_4.0_ssu_defaults_s$((I - 5))" ;;
  8)           LOGDIR="$D10/d10_CO_ssu_defaults_s0" ;;
  9|10|11|12)  LOGDIR="$G5/g5_${CO_SCAN[$((I - 9))]}_ssu_defaults_s0" ;;
  13|14|15|16) LOGDIR="$G4/g4_${C2_SCAN[$((I - 13))]}_ssu_defaults_s0" ;;
  17)          LOGDIR="$E14/e14_N2_4.0_spring_mu0.99_s0" ;;
  18)          LOGDIR="$E14/e14_N2_4.0_prime_sr_s0" ;;
  19)          LOGDIR="$D10/d10_N2_eq_spring_mu0.99_s0" ;;
  20)          LOGDIR="$H1/h1_N2_4.0_e14s0_dense"
               SEL=(--offsets 2000,1000,500,200,50,20) ;;
esac

if [[ ! -f "$LOGDIR/config.json" ]]; then
  echo "ERROR: $LOGDIR not found." >&2
  exit 1
fi

python -c "import jax; print('jax devices:', jax.devices())"
echo "I3 gram scale task=$I logdir=$LOGDIR ${SEL[*]}  $(date -Is)"

python slurm/i3_gram_scale.py \
  --logdir "$LOGDIR" \
  "${SEL[@]}" \
  --nblocks 50 \
  --out "$OUT"

echo "I3 gram scale done $(date -Is)"
