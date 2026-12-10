#!/bin/bash
#SBATCH -J joint_windows
#SBATCH --partition=gpu
#SBATCH --gres=gpu:tesla:1
#SBATCH -t 03:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH -o logs/joint-windows-%j.out

# Option 3c / SAM peaks: one frozen Team 2 joint run (scripts/evaluate_joint.py, val, flip TTA, --two-pass) per Team 1
# window, one after the other on one GPU (~5 min each on a V100). Then compare them locally with
# scripts/multi_window.py on the copied predictions.csv files.
#   WINDOWS="hybrid=/path/hybrid_ugi_local.csv crop50=/path/ugi_crop_io50.csv"   name=centres.csv, space-separated
#   LESIONS=/path/lesions.csv CKPT=/path/last.pt OUTROOT=/path/windows sbatch scripts/joint_windows.sbatch
# A window whose OUTROOT/<name>/summary.csv exists is skipped, so the same job can be resubmitted with more windows.
# A half-written OUTROOT/<name> (no summary.csv) is left alone and reported: remove it by hand, then resubmit.

set -euo pipefail
umask 002
module purge
module load python
source "${VENV:-$HOME/venvs/lesionlocator}/bin/activate"   # ~/venvs/lesion lacks dynamic_network_architectures
export PYTHONPATH=src
export OMP_NUM_THREADS=1
RAW=${RAW:-/gpfs/helios/projects/ml_project_lesion_tracking/data}
: "${WINDOWS:?set WINDOWS}" "${LESIONS:?set LESIONS}" "${CKPT:?set CKPT}" "${OUTROOT:?set OUTROOT}"
SPLIT=${SPLIT:-val}

for spec in $WINDOWS; do
  name=${spec%%=*}
  centres=${spec#*=}
  out=$OUTROOT/$name
  if [[ -s $out/summary.csv ]]; then echo "skip $name: done"; continue; fi
  if [[ -e $out ]]; then echo "skip $name: $out exists without summary.csv (failed run?)"; continue; fi
  echo "== $name: $centres"
  python scripts/evaluate_joint.py --raw "$RAW" --lesions "$LESIONS" --centres "$centres" --ckpt $CKPT \
      --out "$out" --split "$SPLIT" --device cuda --template-k 5 --two-pass | tail -12
done
