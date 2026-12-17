#!/bin/bash
# I5 -- SS-SPRING (AdaSPRING in the manuscript) with the damping tied to the Gram scale,
# on every remaining system of the manuscript's results table: C, N, O, H4 (square),
# N2 at equilibrium and CO. N2 at 4.0 Bohr is already done (I4, 8 seeds, 0/8 diverged,
# 11.76 +/- 1.02 mHa above reference).
#
# WHY. I4 showed the Gram-tied damping removes the divergence on stretched N2 without
# costing accuracy there. The table can only carry one AdaSPRING, so the same setting
# has to be run on the other six systems. This is also the no-harm test: the constant
# 2.4e-6 was set from one N2_eq checkpoint, and nothing yet shows what damping it
# produces on the atoms or H4, or over a whole training run.
#
# THE ONE CHANGE against the runs now in the table:
#     --config.vmc.optimizer.same_sampled_spring_unified.relative_damping=2.4e-6
#     damping = max(1e-3, relative_damping * gram_max), main and probe solves
# the same constant as I4. Everything else is copied from the batch file that produced
# each system's AdaSPRING cell (arm ssu_defaults), including the seeds, so every run
# here is paired with an existing one:
#
#   tasks   system   seeds  eta    eval nchains / nburn   paired with        limit
#   0-4     carbon   0-4    0.02   2000 / 5000            D7  ssu_defaults   24 h
#   5-9     N        0-4    0.02   2000 / 5000            D9  ssu_defaults   24 h
#   10-14   O        0-4    0.02   2000 / 5000            D9  ssu_defaults   24 h
#   15-19   H4       0-4    0.02   2000 / 5000            D7  ssu_defaults   24 h
#   20-22   N2_eq    0-2    0.002  1000 / 10000           D10 ssu_defaults   36 h
#   23-25   CO       0-2    0.002  1000 / 10000           D10 ssu_defaults   36 h
#
# All: inverse_time schedule with decay 1e-4, norm cap 1e-3, mu = 0 (initial beta),
# 100k epochs, 20k eval epochs, check_for_nans. H4 is the 4.0 Bohr square (preset H4),
# the geometry in the table.
#
# Every run logs gram_max, gram_min, damping_eff, gram_top_weight and gram_row_ratio
# per epoch. damping_eff is the thing to look at first: where it stays at 1e-3 the run
# is the old optimizer and should reproduce the table within seed noise.
#
# HOW TO READ IT (fixed before the run):
#   no harm     per system, the eval energy is within seed noise of the existing
#               AdaSPRING cell (D7 / D9 / D10) and nothing diverges. None of these
#               six systems diverged before, so any divergence here is a regression.
#   harm        a system clearly worse than its existing cell -> the constant does not
#               transfer; look at that system's damping_eff trace before anything else.
#
# COST. 26 runs. D7/D9 measured ~7-8 h per atom or H4 run and D10 ~13-14 h per
# molecule run: about 235 GPU-h. One system at a time, e.g. carbon only:
#     sbatch --array=0-4 slurm/i5_table_gram_damping_100k.sbatch
#
# The time limit below is the molecules' 36 h; the atoms finish well inside it.
#
# Submit from the vmcnet repo root:
#     sbatch slurm/i5_table_gram_damping_100k.sbatch
# Readout:
#     python slurm/divergence_check.py --experiment I5
#     python slurm/parse_eval_energies.py --experiment I5
# and the existing cells to compare against (arm ssu_defaults in each):
#     python slurm/parse_eval_energies.py --experiment D7 D9 D10
#
#SBATCH --job-name=i5-table-gram-damping
#SBATCH --account=co_esmath
#SBATCH --partition=savio3_gpu
#SBATCH --qos=esmath_gpu3_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:GTX2080TI:1
#SBATCH --cpus-per-task=2
#SBATCH --time=36:00:00
#SBATCH --array=0-25
#SBATCH --output=slurm-%x-%A_%a.out
#SBATCH --exclude=n0135.savio3

set -eo pipefail
export PATH="/global/scratch/users/$USER/envs/vmcnet/bin:$PATH"
set -u

export WANDB_MODE=offline
export WANDB_DIR="/global/scratch/users/$USER/wandb"
mkdir -p "$WANDB_DIR"

cd "$SLURM_SUBMIT_DIR"
LOGROOT="/global/scratch/users/$USER/vmcnet_logs/phase_i/i5_table_gram_damping_100k"
mkdir -p "$LOGROOT"

SSU=same_sampled_spring_unified
NEPOCHS=100000
# 1e-3 / 422: the default damping as a fraction of N2_eq's largest Gram eigenvalue.
# The same constant as I4.
REL_DAMPING=2.4e-6

I=$SLURM_ARRAY_TASK_ID
if (( I < 20 )); then
  # Atoms and H4: the D7 / D9 protocol, 5 seeds each.
  SMALL=(carbon N O H4)
  PRESET=${SMALL[$((I / 5))]}
  SEED=$((I % 5))
  ETA=0.02
  EVAL_NCHAINS=2000
  EVAL_NBURN=5000
else
  # 14-electron molecules: the D10 protocol, 3 seeds each. eval.nchains=1000 because
  # the presets' 2000 runs out of memory at 14 electrons on an 11GB 2080TI.
  MOLS=(N2_eq CO)
  PRESET=${MOLS[$(((I - 20) / 3))]}
  SEED=$(((I - 20) % 3))
  ETA=0.002
  EVAL_NCHAINS=1000
  EVAL_NBURN=10000
fi

TAG=ssu_reldamp
RUN_NAME="i5_${PRESET}_${TAG}_s${SEED}"

export WANDB_TAGS="i5,phase-i,100k,table,gram-damping,arm-${TAG},sys-${PRESET}"
export WANDB_NOTES="I5 runs SS-SPRING with the damping tied to the Gram scale, \
damping = max(1e-3, 2.4e-6 * gram_max) in the main and probe solves, on the six \
systems of the results table other than N2 at 4.0 Bohr (done in I4: 0/8 diverged). \
Each run copies the protocol and seed of the existing AdaSPRING cell for its system \
(D7 for carbon and H4, D9 for N and O, D10 for N2_eq and CO), so the only difference \
is relative_damping. It is the no-harm test of the I4 fix and the source of a \
consistent AdaSPRING column. ${PRESET}, seed ${SEED}, eta ${ETA}."

if [[ -e "$LOGROOT/$RUN_NAME" ]]; then
  echo "ERROR: $LOGROOT/$RUN_NAME already exists; move or delete it first." >&2
  exit 1
fi

python -c "import jax; print('jax devices:', jax.devices())"
echo "I5 arm=$TAG preset=$PRESET seed=$SEED eta=$ETA relative_damping=$REL_DAMPING nepochs=$NEPOCHS  $(date -Is)"

vmc-molecule \
  --presets.path="preset_configs/${PRESET}.json" \
  --config.logdir="$LOGROOT" \
  --config.save_to_current_datetime_subfolder=False \
  --config.subfolder_name="$RUN_NAME" \
  --config.vmc.optimizer_type="$SSU" \
  --config.vmc.optimizer."$SSU".learning_rate="$ETA" \
  --config.vmc.optimizer."$SSU".mu=0.0 \
  --config.vmc.optimizer."$SSU".relative_damping="$REL_DAMPING" \
  --config.vmc.optimizer."$SSU".schedule_type=inverse_time \
  --config.vmc.optimizer."$SSU".learning_decay_rate=0.0001 \
  --config.vmc.optimizer."$SSU".constrain_norm=True \
  --config.vmc.optimizer."$SSU".norm_constraint=0.001 \
  --config.vmc.nepochs="$NEPOCHS" \
  --config.vmc.checkpoint_every=10000 \
  --config.vmc.check_for_nans=True \
  --config.eval.nchains="$EVAL_NCHAINS" \
  --config.eval.nburn="$EVAL_NBURN" \
  --config.eval.nepochs=20000 \
  --config.initial_seed="$SEED" \
  --config.wandb.mode=offline \
  --config.wandb.project=vmcnet-phase-i \
  --config.wandb.group="i5-table-${PRESET}" \
  --config.wandb.name="$RUN_NAME"

echo "I5 done $(date -Is)"
