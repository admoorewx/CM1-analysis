#!/bin/bash
# From updraft to surface wind, for every run in the config's jobs block. Copy to
# jobs/local/ (gitignored), fill in the placeholders, and submit from the repo root
# in two steps: one array task per run, then the comparisons when they have ended.
#   CONFIG=config/local/YOUR_CONFIG.yaml
#   N=$(cm1plot config $CONFIG runs | wc -l)
#   JOB=$(sbatch --parsable --array=0-$((N-1)) jobs/local/mechanism.sbatch $CONFIG)
#   sbatch --dependency=afterany:${JOB%%;*} jobs/local/mechanism.sbatch $CONFIG
# To resubmit after a timeout, repeat the same commands; sums already saved are reused.
#SBATCH --job-name=cm1-mechanism
#SBATCH --partition=normal
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=cm1-mechanism_%A_%a.log
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=YOUR_EMAIL

set -eo pipefail
source activate cm1analysis
set -u
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

CONFIG=${1:?give the config file as the first argument}

if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  mapfile -t RUNS < <(cm1plot config "$CONFIG" runs)
  RUN=${RUNS[$SLURM_ARRAY_TASK_ID]}
  # A problem is reported and marks the task as failed, but the readable files are still used.
  status=0
  cm1plot check mechanism "$RUN" -c "$CONFIG" || status=1
  cm1plot run mechanism "$RUN" -c "$CONFIG" || status=1
  exit $status
fi

status=0
for GROUP in $(cm1plot config "$CONFIG" experiments) all; do
  cm1plot run mechanism -c "$CONFIG" -e "$GROUP" --scope experiment || status=1
done
exit $status
