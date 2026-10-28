#!/bin/bash
#SBATCH -J train_sdm                  # Job name
#SBATCH -o watch_folder/%x_%j.out     # output file (%j expands to jobID)
#SBATCH -N 1                          # Total number of nodes requested
#SBATCH --get-user-env                # retrieve the users login environment
#SBATCH --mem=64000                   # server memory requested (per node)
#SBATCH -t 960:00:00                  # Time limit (hh:mm:ss)
#SBATCH --partition=kuleshov          # Request partition
#SBATCH --constraint="[a5000|a6000|a100|3090]"
#SBATCH --constraint="gpu-mid|gpu-high"
#SBATCH --ntasks-per-node=8
#SBATCH --gres=gpu:8                  # Type/number of GPUs needed
#SBATCH --open-mode=append            # Do not overwrite logs
#SBATCH --requeue                     # Requeue upon pre-emption

# Simplex Diffusion Model on OWT (arXiv:2609.35553, Sec. J.6):
# 12-layer DiT, batch 512, Adam lr 3e-4 (2.5k warmup, constant),
# EMA 0.9999, 1M steps, 64 sampling steps.
# Note: the paper trains in full fp32; models/dit.py runs the blocks
# in bf16 (for every algorithm here, so comparisons stay matched).
# For the Argmax + SC variant, set algo.input=argmax,
# algo.self_conditioning=True and trainer.max_steps=770000.
srun python -u -m main \
  loader.batch_size=32 \
  loader.eval_batch_size=8 \
  data=openwebtext-split \
  wandb.name=sdm-owt \
  model=small \
  algo=sdm \
  model.length=1024 \
  sampling.steps=64 \
  eval.generate_samples=False
