#!/bin/bash
# activation patching of the order effect, one model. usage: job.sh <hf_model>
#SBATCH --partition=batch_ugrad
#SBATCH --gres=gpu:normal:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=32G
#SBATCH --time=0-05:00:00
set -eo pipefail
R=/ceph_data/jihye4118/LLM-MCQ-Bias/order_patch; K=/ceph_data/jihye4118/LLM-MCQ-Bias/attn_block/out; SRC=/ceph_data/jihye4118/LLM-MCQ-Bias-eps0/code
source /ceph_data/jihye4118/miniconda3/etc/profile.d/conda.sh; conda activate llm
export HF_HOME=/nas2/data/jihye4118/hf_cache HF_HUB_CACHE=/nas2/data/jihye4118/hf_cache HF_HUB_OFFLINE=1 HF_HUB_DISABLE_XET=1
export TOKENIZERS_PARALLELISM=false WANDB_MODE=online WANDB_DIR=$R PYTHONPATH=$SRC PYTHONDONTWRITEBYTECODE=1
W=$R/run_${1##*/}; mkdir -p $W $R/out; ln -sfn $SRC/data_arc $W/data_arc; cd $W
echo "[env] node=$(hostname) job=$SLURM_JOB_ID model=$1 HF_HUB_CACHE=$HF_HUB_CACHE start=$(date +%T)"
md5sum $R/order_patch.py $R/order_term.py $SRC/eval_clm_utils.py
python -u $R/order_patch.py --model "$1" --task arc --ranks $K/arc__${1##*/}.npz --out $R/out --cache_dir /nas2/data/jihye4118/hf_small
echo "[alldone] $1 $(date +%T)"
