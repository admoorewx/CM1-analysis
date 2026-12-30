#!/bin/bash
# Trailing-convection analysis of a full run, as a job array. Copy to jobs/local/
# (gitignored), fill in the placeholders there, and submit from the repo root:
#   sbatch jobs/local/trailing.sbatch
# To resubmit after a timeout, run the same command; finished plots are skipped.
# After changing the analysis code, delete the plots' .done/ folders first.
#SBATCH --job-name=cm1-trailing
#SBATCH --partition=normal
#SBATCH --array=0-4
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=cm1-trailing_%A_%a.log
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=YOUR_EMAIL

set -eo pipefail
source activate cm1analysis
set -u
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

CONFIG=config/local/YOUR_CONFIG.yaml
RUN=$(cm1plot config "$CONFIG" reference)   # the control run; or give a run directory

# One entry per task. The first three plots share one pass over the files.
PLOTS=(
  trailing_swath,trailing_wind_area,trailing_intensity
  trailing_cooling
  trailing_arrival
  trailing_parcels
  trailing_regions
)

# Stops here if a file is truncated, rather than hours into the run.
cm1plot check trailing "$RUN" -c "$CONFIG"
cm1plot run trailing "$RUN" -c "$CONFIG" --plots "${PLOTS[$SLURM_ARRAY_TASK_ID]}" --skip-existing
