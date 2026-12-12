#!/bin/bash
# One-time setup for scripts/team1_sam.sbatch, on the login node (it has internet). Does not touch ~/venvs/lesion.
# 1. venv ~/venvs/sam: Python 3.9 (cluster module), torch 1.9.0 + cu111 (download.pytorch.org), mmcv-full 1.4.7
#    (prebuilt wheel from download.openmmlab.com), mmdet 2.20.0 and the small packages from PyPI.
# 2. The official code: github.com/alibaba-damo-academy/self-supervised-anatomical-embedding-v2 (MIT licence) at a
#    fixed commit, and the UAE-S checkpoint SAMv2_iter_20000.pth from ModelScope (viggin/
#    Self-supervised_Anatomical_Embeddings, revision v1.0.0), checked against its published SHA-256.
set -euo pipefail
umask 002
DEST=${DEST:-/gpfs/helios/projects/ml_project_lesion_tracking/scratch/sam_uae}
VENV=${VENV:-~/venvs/sam}
COMMIT=035bbfc1816e40c122303a5e21accbdc35beac43
CKPT_SHA=a094d5eef867504defdc4c8e1d950835c4eb8aaa19de2027bb1a194781e423e3  # SHA-256 that ModelScope lists for SAMv2_iter_20000.pth

module purge
module load python/3.9.12
[ -d "$VENV" ] || python -m venv "$VENV"
source "$VENV/bin/activate"
pip install -q --upgrade "pip<24"
pip install -q torch==1.9.0+cu111 torchvision==0.10.0+cu111 -f https://download.pytorch.org/whl/torch_stable.html
pip install -q mmcv-full==1.4.7 -f https://download.openmmlab.com/mmcv/dist/cu111/torch1.9.0/index.html
pip install -q mmdet==2.20.0 "numpy<1.24" "torchio==0.18.92" nibabel SimpleITK "scikit-image<0.22" statsmodels \
    matplotlib "pandas<2.1" scipy
python -c "import torch, mmcv, mmdet; print('torch', torch.__version__, 'mmcv', mmcv.__version__, 'mmdet', mmdet.__version__)"

mkdir -p "$DEST"
REPO="$DEST/self-supervised-anatomical-embedding-v2"
if [ ! -d "$REPO" ]; then
    git clone -q https://github.com/alibaba-damo-academy/self-supervised-anatomical-embedding-v2.git "$REPO"
fi
git -C "$REPO" checkout -q "$COMMIT"
mkdir -p "$REPO/checkpoints"
CK="$REPO/checkpoints/SAMv2_iter_20000.pth"
if [ ! -f "$CK" ]; then
    curl -fL --retry 3 -o "$CK.tmp" \
        "https://www.modelscope.cn/api/v1/models/viggin/Self-supervised_Anatomical_Embeddings/repo?Revision=v1.0.0&FilePath=checkpoints/SAMv2_iter_20000.pth"
    mv "$CK.tmp" "$CK"
fi
sha256sum "$CK" | grep -q "^$CKPT_SHA " || { echo "checkpoint SHA-256 does not match"; exit 1; }
echo "setup ok: $REPO, $VENV"
