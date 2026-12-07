#!/bin/bash
# I2 -- calibrate the controller's beta against the probe step on frozen systems.
# Companion to I1 (slurm/i1_energy_scale.py), which measures the energy scale h. I1
# says what the probe's step SHOULD be (eta_applied * h); I2 says what beta the
# controller picks at that step, and whether the run's own beta is still stable there.
#
# WHAT RUNS. slurm/h1_frozen_probe.py (theta frozen, MCMC supplying fresh rows, the
# module's own probe recursion and controller) with the probe step multiplied by
# 1, 3, 10, 30, 100, 300 via --probe-lr-mult, on three healthy epoch-10000 systems:
#    0-5    N2_4.0  E14 s0   (the failing cell, 2-4k epochs before its event)
#    6-11   N2_eq   D10 s0
#   12-17   CO      D10 s0
# Arms per task, 2 targets x* each: beta fixed at 0.99 and at the run's own beta, plus
# a FRESH adaptive controller. 3000 frozen steps.
#
# READING IT, together with I1. In these runs probe_lr = 0.002 and the applied main
# step at 10k is 0.001 * cap, so the matched multiplier is m* = 0.5 * cap * h.
#   - "adaptive b=" at m* is the beta a curvature-matched probe would hand the main
#     iteration. The fix needs it at or below ~0.99 on N2_4.0 (E16: 0.995 diverges
#     2/3, 0.99 survives) while staying near 0.995+ on N2_eq and CO.
#   - "beta=run" at m*: g > 1 (growing) means the run's beta is unstable at the
#     matched step on a noise-free consistent system -- the direct form of the
#     hypothesis. g < 1 at m* on N2_4.0 means the step mismatch does not make the
#     run's beta unstable.
#   - If "adaptive b=" does not fall as the multiplier rises, a larger probe step
#     cannot lower beta and the curvature-matched probe step is dead whatever h is.
#
# COST. ~25 min per task (H1), 18 tasks ~8 GPU-h. A task whose probes all overflow
# stops early.
#
# Submit from the vmcnet repo root:
#     sbatch slurm/i2_probe_step_calibration.sbatch
# READOUT, afterwards, on the login node:
#     python slurm/h1_frozen_probe.py --summary \
#         /global/scratch/users/$USER/vmcnet_logs/phase_i/i2_probe_step
#
#SBATCH --job-name=i2-probe-step
#SBATCH --account=co_esmath
#SBATCH --partition=savio3_gpu
#SBATCH --qos=esmath_gpu3_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:GTX2080TI:1
#SBATCH --cpus-per-task=2
#SBATCH --time=02:00:00
#SBATCH --array=0-17
#SBATCH --output=slurm-%x-%A_%a.out
#SBATCH --exclude=n0135.savio3

set -eo pipefail
export PATH="/global/scratch/users/$USER/envs/vmcnet/bin:$PATH"
set -u

cd "$SLURM_SUBMIT_DIR"
L="/global/scratch/users/$USER/vmcnet_logs"
OUT="$L/phase_i/i2_probe_step"
mkdir -p "$OUT"

MULTS=(1 3 10 30 100 300)
MULT=${MULTS[$((SLURM_ARRAY_TASK_ID % 6))]}
case $((SLURM_ARRAY_TASK_ID / 6)) in
  0) LOGDIR="$L/phase_e/e14_n2_stretched_100k/e14_N2_4.0_ssu_defaults_s0" ;;
  1) LOGDIR="$L/phase_d/d10_hometurf_100k/d10_N2_eq_ssu_defaults_s0" ;;
  2) LOGDIR="$L/phase_d/d10_hometurf_100k/d10_CO_ssu_defaults_s0" ;;
esac

if [[ ! -f "$LOGDIR/checkpoints/10000.npz" ]]; then
  echo "ERROR: $LOGDIR/checkpoints/10000.npz not found." >&2
  exit 1
fi

python -c "import jax; print('jax devices:', jax.devices())"
echo "I2 probe step logdir=$LOGDIR mult=$MULT  $(date -Is)"

python slurm/h1_frozen_probe.py \
  --logdir "$LOGDIR" \
  --ckpts 10000.npz \
  --probe-lr-mult "$MULT" \
  --betas 0.99,run \
  --nxstar 2 \
  --nsteps 3000 \
  --out "$OUT"

echo "I2 probe step done $(date -Is)"
