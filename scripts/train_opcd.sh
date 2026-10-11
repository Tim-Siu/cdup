#!/usr/bin/env bash
# One fresh student sample per visit, scored under the frozen teacher context.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
: "${MODEL:?Set MODEL to the initial local checkpoint}"
: "${DATA:?Set DATA to the prefix parquet}"
: "${OUT:?Set OUT to a new output directory}"
: "${PREFIX_ROWS:?Set PREFIX_ROWS to the number of parquet rows}"
[[ ! -e "$OUT" ]] || { echo "Output already exists: $OUT" >&2; exit 2; }
export PYTHONPATH="$ROOT/external/OPD/verl:$ROOT/src:${PYTHONPATH:-}"
export WANDB_MODE=disabled
export HYDRA_FULL_ERROR=1
STUDENT_MODEL=$MODEL
TEACHER_MODEL=$MODEL
TRAIN_DATA=$DATA
RUN_NAME=${RUN_NAME:-opcd}
OPD_ACTOR_LR=1e-5
train_batch_size=64
mini_batch_size=64
micro_batch_size=${MICRO_BATCH_SIZE:-4}
train_max_samples=-1
student_max_prompt_length=${STUDENT_MAX_PROMPT_LENGTH:-5120}
teacher_max_prompt_length=${TEACHER_MAX_PROMPT_LENGTH:-6144}
rollout_max_model_len=${ROLLOUT_MAX_MODEL_LEN:-8192}
total_epochs=${DATA_EPOCHS:-1}
total_steps=$(( (PREFIX_ROWS / 64) * total_epochs ))
(( total_steps > 0 )) || { echo 'Need at least 64 visits' >&2; exit 2; }
save_freq=${SAVE_FREQ:-$total_steps}
python -m cdup.training.audit_prefixes --data "$DATA" --model "$MODEL" \
  --rows "$PREFIX_ROWS" --student-limit "$student_max_prompt_length" --teacher-limit "$teacher_max_prompt_length"
(( rollout_max_model_len >= student_max_prompt_length + 512 )) || {
  echo 'Rollout context must fit the student prompt plus 512 response tokens' >&2; exit 2;
}
export RAY_TMPDIR="${TMPDIR:-/tmp}/cdup_ray_${SLURM_JOB_ID:-$$}"
RAY_PORT=${RAY_PORT:-$((6400 + ${SLURM_JOB_ID:-$$} % 2000))}
export RAY_ADDRESS="127.0.0.1:$RAY_PORT"
mkdir -p "$RAY_TMPDIR"
ray start --head --num-cpus="${SLURM_CPUS_PER_TASK:-8}" --port="$RAY_PORT" --temp-dir="$RAY_TMPDIR" --include-dashboard=false
cleanup() { pkill -f "$RAY_TMPDIR/session_" >/dev/null 2>&1 || true; }
trap cleanup EXIT
python -m verl.trainer.main_ppo \
  algorithm.adv_estimator=token_reward_direct \
  algorithm.use_kl_in_reward=False \
  data.train_files="$TRAIN_DATA" \
  data.val_files="$TRAIN_DATA" \
  data.train_batch_size="$train_batch_size" \
  data.train_max_samples="$train_max_samples" \
  data.val_max_samples=4 \
  data.max_prompt_length="$student_max_prompt_length" \
  data.max_response_length=512 \
  data.filter_overlong_prompts=False \
  data.truncation=error \
  data.return_raw_chat=True \
  data.shuffle=False \
  data.dataloader_num_workers=4 \
  actor_rollout_ref.model.path="$STUDENT_MODEL" \
  actor_rollout_ref.model.use_remove_padding=False \
  actor_rollout_ref.model.enable_activation_offload=False \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  +actor_rollout_ref.model.override_config.attn_implementation=sdpa \
  actor_rollout_ref.actor.optim.lr="$OPD_ACTOR_LR" \
  actor_rollout_ref.actor.optim.weight_decay=0.01 \
  actor_rollout_ref.actor.ppo_mini_batch_size="$mini_batch_size" \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="$micro_batch_size" \
  actor_rollout_ref.actor.ppo_epochs=1 \
  actor_rollout_ref.actor.use_dynamic_bsz=False \
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu=2048 \
  actor_rollout_ref.actor.use_torch_compile=False \
  actor_rollout_ref.actor.use_kl_loss=False \
  actor_rollout_ref.actor.loss_agg_mode=token-mean \
  actor_rollout_ref.actor.fsdp_config.model_dtype=bf16 \
  actor_rollout_ref.actor.fsdp_config.param_offload=False \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.temperature=1.0 \
  actor_rollout_ref.rollout.top_p=1.0 \
  actor_rollout_ref.rollout.top_k=-1 \
  actor_rollout_ref.rollout.repetition_penalty=1.0 \
  actor_rollout_ref.rollout.n=1 \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.30 \
  actor_rollout_ref.rollout.max_model_len="$rollout_max_model_len" \
  actor_rollout_ref.rollout.max_num_batched_tokens=8192 \
  actor_rollout_ref.rollout.calculate_log_probs=True \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu="$micro_batch_size" \
  +actor_rollout_ref.rollout.log_prob_top_k=0 \
  +actor_rollout_ref.rollout.top_k_strategy=only_stu \
  +actor_rollout_ref.rollout.reward_weight_mode=student_p \
  +actor_rollout_ref.rollout.teacher_temperature=1.0 \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu="$micro_batch_size" \
  reward_model.enable=True \
  reward_model.enable_resource_pool=False \
  reward_model.model.path="$TEACHER_MODEL" \
  reward_model.model.input_tokenizer="$STUDENT_MODEL" \
  reward_model.model.use_remove_padding=False \
  +reward_model.model.attn_implementation=sdpa \
  +reward_model.model.fsdp_config.model_dtype=bf16 \
  reward_model.model.fsdp_config.param_offload=False \
  reward_model.micro_batch_size_per_gpu="$micro_batch_size" \
  +reward_model.use_teacher_prompt=True \
  +reward_model.teacher_max_prompt_length="$teacher_max_prompt_length" \
  custom_reward_function.path="$ROOT/src/cdup/training/zero_reward.py" \
  custom_reward_function.name=compute_score \
  trainer.val_before_train=False \
  trainer.logger='["console"]' \
  trainer.project_name=cdup \
  trainer.experiment_name="$RUN_NAME" \
  trainer.n_gpus_per_node=1 \
  trainer.nnodes=1 \
  trainer.total_epochs="$total_epochs" \
  trainer.total_training_steps="$total_steps" \
  trainer.save_freq="$save_freq" \
  trainer.test_freq=-1 \
  trainer.max_actor_ckpt_to_keep=1 \
  trainer.default_local_dir="$OUT" \
  trainer.resume_mode=disable \
  trainer.is_plot=False

python -m verl.model_merger merge --backend fsdp \
  --local_dir "$OUT/global_step_$total_steps/actor" --target_dir "$OUT/final"
