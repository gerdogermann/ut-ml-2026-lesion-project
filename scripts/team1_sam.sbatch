#!/bin/bash
#SBATCH -J t1_sam
#SBATCH --partition=gpu
#SBATCH --gres=gpu:tesla:1
#SBATCH -t 12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -o logs/t1-sam-%j.out

# Option 4 of reports/Window placement alternatives.md: SAM / UAE anatomical-embedding point match, no training.
# Writes $OUT/centres/sam.csv and sam_fp.csv for train + val only. $T1 (the shared Team 1 folder) is read only.
# Needs the SAM venv and repo (one-time setup on the login node: scripts/team1_sam_setup.sh).
# Check first (mm <-> grid mapping and BL self-match on 3 patients):  CHECK=3 sbatch scripts/team1_sam.sbatch
# Full run, 4 GPUs, then one short job collects:
#   sbatch --array=0-3 scripts/team1_sam.sbatch                    # prints the array job id A
#   sbatch --dependency=afterok:A -t 1:00:00 scripts/team1_sam.sbatch   # all parts done: writes the centres files
# Top 5 SAM peaks per lesion (own OUT):  PEAKS=5 OUT=<scratch>/team1_sam/peaks sbatch --array=0-3 ..., then collect
# Submit from the deployed code folder:  mkdir -p logs && sbatch scripts/team1_sam.sbatch

set -euo pipefail
umask 002
module purge
module load python/3.9.12
source ${VENV:-~/venvs/sam}/bin/activate

RAW=${RAW:-/gpfs/helios/projects/ml_project_lesion_tracking/data}
T1=${T1:-/gpfs/helios/projects/ml_project_lesion_tracking/data/team1}
OUT=${OUT:-/gpfs/helios/projects/ml_project_lesion_tracking/scratch/team1_sam}
SAM_ROOT=${SAM_ROOT:-/gpfs/helios/projects/ml_project_lesion_tracking/scratch/sam_uae/self-supervised-anatomical-embedding-v2}

SHARD=${SHARD:-${SLURM_ARRAY_TASK_ID:+$SLURM_ARRAY_TASK_ID/$SLURM_ARRAY_TASK_COUNT}}  # --array sets it; redo one: SHARD=3/4

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
PYTHONPATH=src python scripts/team1_sam.py "$RAW" "$T1" "$OUT" --sam-root "$SAM_ROOT" --splits train,val \
    ${PATIENTS:+--patients "$PATIENTS"} ${SHARD:+--shard "$SHARD"} ${CHECK:+--check "$CHECK"} ${PEAKS:+--peaks "$PEAKS"}
