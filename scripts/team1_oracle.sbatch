#!/bin/bash
#SBATCH -J t1_oracle
#SBATCH --partition=main
#SBATCH -t 01:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH -o logs/t1-oracle-%j.out

# Option 1 of reports/Window placement alternatives.md: oracle and failure check over the existing Team 1 centres.
# CPU only, reads centres files and image headers. Uses the preprocessing venv (numpy pandas SimpleITK).
# JOINT: a joint predictions.csv (default: none), e.g. the one of row 24 (N3, job 3528825):
#   JOINT=<path to that run's joint/predictions.csv> sbatch scripts/team1_oracle.sbatch
# Submit from the repo root:  mkdir -p logs && sbatch scripts/team1_oracle.sbatch

set -euo pipefail
umask 002
module purge
module load python
source ${VENV:-~/venvs/lesion}/bin/activate

RAW=${RAW:-/gpfs/helios/projects/ml_project_lesion_tracking/data}
T1=${T1:-/gpfs/helios/projects/ml_project_lesion_tracking/data/team1}
OUT=${OUT:-/gpfs/helios/projects/ml_project_lesion_tracking/scratch/team1_oracle}

PYTHONPATH=src python scripts/team1_oracle.py "$T1" --raw "$RAW" --out "$OUT" ${JOINT:+--joint "$JOINT"}
