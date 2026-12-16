#!/bin/bash
# I4 -- full 100k SS-SPRING runs on N2 at 4.0 Bohr with the damping tied to the Gram
# scale. The direct test of the Phase I "Gram scale" lead on the system that diverges;
# the frozen-checkpoint steps before it (I3, the rest of I1, the L-in-the-probe test)
# are parked, see docs/CAMPAIGN_LOG.md, Phase I.
#
# WHY. At epoch 10000 the largest eigenvalue of the sampled Gram T = O O^T / N is
# ~3,660 on N2 at 4.0 Bohr against 422 on N2_eq and 464 on CO (I2 files), while the
# damping is the same absolute 1e-3 on all three. Relative to its Gram, stretched N2
# is regularised 8x more weakly than the systems SS-SPRING is stable on, and its
# float32 negative-eigenvalue floor sits at 8x the damping instead of 1-2.5x.
#
# THE CHANGE (one config value, vmcnet/updates/same_sampled_spring_unified.py):
#     damping = max(1e-3, relative_damping * gram_max)      main solve AND probe solve
# with relative_damping = 2.4e-6 = 1e-3 / 422, i.e. the default damping expressed as a
# fraction of the Gram scale of N2_eq, where the default works. It leaves N2_eq (and
# CO, 464 -> 1.1e-3) essentially unchanged and gives ~9e-3 on N2 at 4.0 Bohr. Everything
# else is E14/E15: same preset, eta, schedule, norm cap, seeds, 100k epochs, eval.
#
# TASKS (array index):
#   0-7   relative damping, seeds 0-7          paired with E14 s0-s2 and E15 s3-s7,
#                                               of which 6/8 diverged (3/3 in E14, at
#                                               epochs 17.3k-23.6k)
#   8-9   CONTROL: absolute damping, seeds 0-1  the E14 cell again, now with the Gram
#                                               logged every epoch up to the event
#
# Every run logs gram_max, gram_min, damping_eff, gram_top_weight (share of the top
# eigenvalue on one walker) and gram_row_ratio (largest / median per-walker Jacobian
# row) to wandb each epoch, so these runs also carry the measurement I3 was written
# for, along the real trajectory.
#
# HOW TO READ IT (fixed before the run):
#   stability   0-1 of 8 diverge -> the Gram-tied damping stabilises the cell
#               (6/8 baseline). 4 or more -> it does not; the lead is dead as a fix.
#               2-3 -> ambiguous, read the Gram traces of the control against the arm.
#   accuracy    a stable arm must also match E14's SPRING(0.99) eval energy
#               (14.990 mHa above reference). F6 was stable and 3-8x less accurate,
#               and was rejected for it.
#   first look  seeds 0-2 at epoch ~25k (about 4-5 h in): E14 lost all three by 23.6k.
#
# COST. ~16 h per surviving run + ~1 h eval; diverged runs stop early
# (check_for_nans). Up to ~170 GPU-h if all ten survive. For a cheaper first pass:
#     sbatch --array=0-2,8 slurm/i4_n2_gram_damping_100k.sbatch
#
# *** PRESET TRAP. *** preset_configs/N2_4.0.json sets eval.nchains=2000, which OOMs at
# 14 electrons on an 11GB 2080TI. Overridden to 1000 below, as E14/E15 do.
#
# Submit from the vmcnet repo root:
#     sbatch slurm/i4_n2_gram_damping_100k.sbatch
# Then, for the stability verdict (reads the .out files):
#     python slurm/divergence_check.py --experiment I4
#
#SBATCH --job-name=i4-n2-gram-damping
#SBATCH --account=co_esmath
#SBATCH --partition=savio3_gpu
#SBATCH --qos=esmath_gpu3_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:GTX2080TI:1
#SBATCH --cpus-per-task=2
#SBATCH --time=36:00:00
#SBATCH --array=0-9
#SBATCH --output=slurm-%x-%A_%a.out
#SBATCH --exclude=n0135.savio3

set -eo pipefail
export PATH="/global/scratch/users/$USER/envs/vmcnet/bin:$PATH"
set -u

export WANDB_MODE=offline
export WANDB_DIR="/global/scratch/users/$USER/wandb"
mkdir -p "$WANDB_DIR"

cd "$SLURM_SUBMIT_DIR"
LOGROOT="/global/scratch/users/$USER/vmcnet_logs/phase_i/i4_n2_gram_damping_100k"
mkdir -p "$LOGROOT"

SSU=same_sampled_spring_unified
PRESET=N2_4.0
ETA=0.002
NEPOCHS=100000
# 1e-3 / 422: the default damping as a fraction of N2_eq's largest Gram eigenvalue.
REL_DAMPING=2.4e-6

I=$SLURM_ARRAY_TASK_ID
if (( I < 8 )); then
  TAG=ssu_reldamp; SEED=$I; REL=$REL_DAMPING
else
  TAG=ssu_absdamp; SEED=$((I - 8)); REL=0.0
fi

RUN_NAME="i4_${PRESET}_${TAG}_s${SEED}"

export WANDB_TAGS="i4,phase-i,100k,stretched,gram-damping,arm-${TAG},sys-${PRESET}"
export WANDB_NOTES="I4 tests whether tying the damping to the Gram scale stabilises \
SS-SPRING on N2 at 4.0 Bohr, where it diverges on 6/8 seeds (E14+E15). The sampled \
Gram's largest eigenvalue is ~8x larger there than on N2_eq or CO at the same absolute \
damping 1e-3. Arm ssu_reldamp uses damping = max(1e-3, 2.4e-6 * gram_max) in the main \
and probe solves; arm ssu_absdamp is the unchanged E14 cell, rerun so the Gram is \
logged up to the event. Otherwise identical to E14/E15 (eta 0.002, inverse_time, norm \
cap 1e-3, 100k epochs, same seeds). Arm ${TAG}, seed ${SEED}."

if [[ -e "$LOGROOT/$RUN_NAME" ]]; then
  echo "ERROR: $LOGROOT/$RUN_NAME already exists; move or delete it first." >&2
  exit 1
fi

python -c "import jax; print('jax devices:', jax.devices())"
echo "I4 arm=$TAG preset=$PRESET seed=$SEED eta=$ETA relative_damping=$REL nepochs=$NEPOCHS  $(date -Is)"

vmc-molecule \
  --presets.path="preset_configs/${PRESET}.json" \
  --config.logdir="$LOGROOT" \
  --config.save_to_current_datetime_subfolder=False \
  --config.subfolder_name="$RUN_NAME" \
  --config.vmc.optimizer_type="$SSU" \
  --config.vmc.optimizer."$SSU".learning_rate="$ETA" \
  --config.vmc.optimizer."$SSU".mu=0.0 \
  --config.vmc.optimizer."$SSU".relative_damping="$REL" \
  --config.vmc.optimizer."$SSU".schedule_type=inverse_time \
  --config.vmc.optimizer."$SSU".learning_decay_rate=0.0001 \
  --config.vmc.optimizer."$SSU".constrain_norm=True \
  --config.vmc.optimizer."$SSU".norm_constraint=0.001 \
  --config.vmc.nepochs="$NEPOCHS" \
  --config.vmc.checkpoint_every=10000 \
  --config.vmc.check_for_nans=True \
  --config.eval.nchains=1000 \
  --config.eval.nburn=10000 \
  --config.eval.nepochs=20000 \
  --config.initial_seed="$SEED" \
  --config.wandb.mode=offline \
  --config.wandb.project=vmcnet-phase-i \
  --config.wandb.group="i4-n2-gram-damping" \
  --config.wandb.name="$RUN_NAME"

echo "I4 done $(date -Is)"
