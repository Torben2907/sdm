#!/bin/bash
#SBATCH -J speedrun                   # Job name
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

# Sample-quality speedrun on OWT: every model gets the same data,
# DiT-small backbone, batch (512 x 1024 tokens), optimizer, EMA and
# evaluation. Every `val_every` optimizer steps, each GPU draws
# `eval_bs * num_sample_batches` unconditional samples
# (256 in total on 8 GPUs) at temperature 1 without nucleus
# sampling, scored by GPT-2 large (val/gen_ppl) and unigram entropy
# (val/sample_entropy). Diffusion models use 64 steps (as in the
# paper), AR samples token by token. Validation time is excluded
# from the clock; compare runs with speedrun_report.py.
#
# Usage: sbatch scripts/speedrun_owt.sh {ar|mdlm|duo|sdm} [max_steps] [tag]
#                                       [val_every]
# `tag` names the output dir (outputs/speedrun/<tag>) and the WandB
# run; it defaults to the algo. A run with an existing tag resumes
# from outputs/speedrun/<tag>/checkpoints/last.ckpt. `val_every`
# (optimizer steps, default 2500) sets the eval and checkpoint
# interval. The env var BATCH_SIZE overrides the per-GPU micro-batch.

algo=$1
max_steps=${2:-100000}
tag=${3:-$algo}
val_every=${4:-2500}  # optimizer steps
num_gpus=$(nvidia-smi -L | wc -l)
batch_size=${BATCH_SIZE:-32}

case $algo in
  ar)
    algo_args=(algo=ar) ;;
  mdlm)
    algo_args=(algo=mdlm sampling.predictor=ancestral_cache) ;;
  duo)
    # Duo++ curriculum, scaled to the run (the paper: 0 -> 500k of 1M).
    algo_args=(algo=duo
      algo.curriculum.mode=poly9
      algo.curriculum.gumbel_tau_log10_start=-3.0
      algo.curriculum.gumbel_tau_log10_end=-3.0
      algo.curriculum.gamma_min=-3.55
      algo.curriculum.gamma_max=-1.85
      algo.curriculum.start=0
      algo.curriculum.end=$((max_steps / 2))) ;;
  sdm)
    # Noising materializes several (B, L, vocab) float32 tensors
    # (~10 GiB peak at B=8), so B=32 OOMs on 40GB GPUs.
    batch_size=${BATCH_SIZE:-8}
    algo_args=(algo=sdm) ;;
  *)
    echo "Unknown algo: $algo (expected ar|mdlm|duo|sdm)"; exit 1 ;;
esac
accumulate=$((512 / (num_gpus * batch_size)))

export HYDRA_FULL_ERROR=1
python -u -m main \
  "${algo_args[@]}" \
  data=openwebtext-split \
  model=small \
  model.length=1024 \
  loader.global_batch_size=512 \
  loader.batch_size=$batch_size \
  loader.eval_batch_size=8 \
  loader.num_workers=16 \
  trainer.max_steps=$max_steps \
  trainer.val_check_interval=$((val_every * accumulate)) \
  trainer.limit_val_batches=8 \
  "callbacks=[checkpoint_every_n_steps,learning_rate_monitor,speedrun]" \
  callbacks.checkpoint_every_n_steps.every_n_train_steps=$val_every \
  eval.generate_samples=True \
  eval.compute_generative_perplexity=True \
  sampling.steps=64 \
  sampling.num_sample_batches=4 \
  sampling.p_nucleus=1.0 \
  hydra.run.dir=outputs/speedrun/$tag \
  wandb.name=speedrun-owt-$tag
