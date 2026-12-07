#!/bin/bash
# I1 -- measure the energy scale h along the optimizer's own update at existing
# checkpoints, to test whether the SS-SPRING probe runs at the wrong Kaczmarz++ step.
# Plan, estimators and reading: the docstring of slurm/i1_energy_scale.py.
#
# THE HYPOTHESIS IN ONE LINE. eta = eta1 * eta2 with eta1 = 1/h and eta2 = eta * h; the
# probe uses step eta (h = 1 Ha). If h >> 1 on stretched N2 the probe certifies more
# momentum than the main iteration tolerates.
#
# TASKS (array index). No training; theta is frozen at each checkpoint. All at the
# epoch-10000 checkpoint (lr has decayed to eta/2 = 0.001 there in every run) unless
# noted, so the cells are comparable.
#    0-2   N2_4.0  SS-SPRING  E14 s0-s2      the failing cell, still healthy at 10k
#    3     N2_4.0  SPRING .99 E14 s0         same system, the optimizer that survives
#    4-6   N2_eq   SS-SPRING  D10 s0-s2      healthy, SS-SPRING is the best arm
#    7-9   CO      SS-SPRING  D10 s0-s2      healthy, SS-SPRING is the best arm
#   10     N2_eq   SPRING .99 D10 s0
#   11-14  N2_2.4 / 2.8 / 3.2 / 3.6  SS-SPRING  G1 s0   the bond scan: h versus stretch
#   15     C2_4.66 SS-SPRING  G4 s0          a stretched dimer that never diverges
#   16     CO_4.31 SS-SPRING  G5 s0          a stretched dimer that rarely diverges
#   17     N2_4.0  H1 dense replay of E14 s0: healthy + event-2000/-1000/-500/-200/-50/-20
#   18     N2_4.0  H1 dense replay of E15 s7 (no event by 16k): its first and last ckpt
#
# COST. Per checkpoint: one training-step-like solve plus ~8 local-energy evaluations
# and 12 parameter-JVPs of the local energy on 2000 walkers per repeat, 8 repeats.
# Expect 5-15 min per checkpoint after compilation; task 17 does up to 7 checkpoints.
# ~4 GPU-h in total.
#
# Submit from the vmcnet repo root:
#     sbatch slurm/i1_energy_scale.sbatch
# READOUT, afterwards, on the login node:
#     python slurm/i1_energy_scale.py --summary \
#         /global/scratch/users/$USER/vmcnet_logs/phase_i/i1_energy_scale
# If a task dies with an out-of-memory error, resubmit it with a smaller walker chunk:
#     BATCH=100 sbatch --array=<index> slurm/i1_energy_scale.sbatch
#
#SBATCH --job-name=i1-energy-scale
#SBATCH --account=co_esmath
#SBATCH --partition=savio3_gpu
#SBATCH --qos=esmath_gpu3_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:GTX2080TI:1
#SBATCH --cpus-per-task=2
#SBATCH --time=03:00:00
#SBATCH --array=0-18
#SBATCH --output=slurm-%x-%A_%a.out
#SBATCH --exclude=n0135.savio3

set -eo pipefail
export PATH="/global/scratch/users/$USER/envs/vmcnet/bin:$PATH"
set -u

cd "$SLURM_SUBMIT_DIR"
L="/global/scratch/users/$USER/vmcnet_logs"
OUT="$L/phase_i/i1_energy_scale"
mkdir -p "$OUT"

E14="$L/phase_e/e14_n2_stretched_100k"
D10="$L/phase_d/d10_hometurf_100k"
G1="$L/phase_g/g1_n2_bond_scan"
G4="$L/phase_g/g4_c2_stretch_scan"
G5="$L/phase_g/g5_co_stretch_scan"
H1="$L/phase_h/h1_dense_replay"

SEL=(--ckpts 10000.npz)
case "$SLURM_ARRAY_TASK_ID" in
  0|1|2)  LOGDIR="$E14/e14_N2_4.0_ssu_defaults_s$((SLURM_ARRAY_TASK_ID))" ;;
  3)      LOGDIR="$E14/e14_N2_4.0_spring_mu0.99_s0" ;;
  4|5|6)  LOGDIR="$D10/d10_N2_eq_ssu_defaults_s$((SLURM_ARRAY_TASK_ID - 4))" ;;
  7|8|9)  LOGDIR="$D10/d10_CO_ssu_defaults_s$((SLURM_ARRAY_TASK_ID - 7))" ;;
  10)     LOGDIR="$D10/d10_N2_eq_spring_mu0.99_s0" ;;
  11)     LOGDIR="$G1/g1_N2_2.4_ssu_defaults_s0" ;;
  12)     LOGDIR="$G1/g1_N2_2.8_ssu_defaults_s0" ;;
  13)     LOGDIR="$G1/g1_N2_3.2_ssu_defaults_s0" ;;
  14)     LOGDIR="$G1/g1_N2_3.6_ssu_defaults_s0" ;;
  15)     LOGDIR="$G4/g4_C2_4.66_ssu_defaults_s0" ;;
  16)     LOGDIR="$G5/g5_CO_4.31_ssu_defaults_s0" ;;
  17)     LOGDIR="$H1/h1_N2_4.0_e14s0_dense"
          SEL=(--offsets 2000,1000,500,200,50,20) ;;
  18)     LOGDIR="$H1/h1_N2_4.0_e15s7_dense"
          FIRST=$(ls "$LOGDIR"/checkpoints/ | grep -E '^[0-9]+\.npz$' | sort -n | head -1)
          LAST=$(ls "$LOGDIR"/checkpoints/ | grep -E '^[0-9]+\.npz$' | sort -n | tail -1)
          SEL=(--ckpts "$FIRST,$LAST") ;;
esac

if [[ ! -f "$LOGDIR/config.json" ]]; then
  echo "ERROR: $LOGDIR not found." >&2
  exit 1
fi

python -c "import jax; print('jax devices:', jax.devices())"
echo "I1 energy scale task=$SLURM_ARRAY_TASK_ID logdir=$LOGDIR ${SEL[*]}  $(date -Is)"

python slurm/i1_energy_scale.py \
  --logdir "$LOGDIR" \
  "${SEL[@]}" \
  --nrep 8 \
  --decorr 3 \
  --batch-size "${BATCH:-250}" \
  --out "$OUT"

echo "I1 energy scale done $(date -Is)"
