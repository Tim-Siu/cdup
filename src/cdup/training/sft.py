from __future__ import annotations
from ..io import sha256 as sha256_file
import json
import logging
import math
import random
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List
import torch
from torch.utils.data import Dataset
from transformers import Trainer

log = logging.getLogger(__name__)


def render_chat_training_text(tokenizer, prompt: str, response: str) -> tuple[str, str]:
    """Return the serving prefix and exact model-specific assistant completion."""
    user_message = {"role": "user", "content": prompt}
    prefix = tokenizer.apply_chat_template(
        [user_message], tokenize=False, add_generation_prompt=True
    )
    completed_turn = tokenizer.apply_chat_template(
        [user_message, {"role": "assistant", "content": response}],
        tokenize=False,
        add_generation_prompt=False,
    )
    if not completed_turn.startswith(prefix):
        raise ValueError(
            "student chat template does not preserve the generation prompt as the prefix of a completed assistant turn"
        )
    completion = completed_turn[len(prefix) :]
    if not completion.startswith(response):
        raise ValueError(
            "student chat template rewrote the assistant response; refusing to train on a target that differs from the teacher label"
        )
    return (prefix, completion)


def render_message_training_text(
    tokenizer, messages: List[Dict[str, Any]], response: str
) -> tuple[str, str]:
    """Render an exact multi-turn request followed by one assistant target."""
    if not messages or not all(
        (
            isinstance(message, dict)
            and isinstance(message.get("role"), str)
            and isinstance(message.get("content"), str)
            for message in messages
        )
    ):
        raise ValueError("messages must be a nonempty list of text chat messages")
    prefix = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    sentinel = "__ASSISTANT_RESPONSE_BOUNDARY__"
    if sentinel in response or any(
        (sentinel in message["content"] for message in messages)
    ):
        raise ValueError(
            "assistant suffix sentinel unexpectedly appears in training row"
        )
    completed_probe = tokenizer.apply_chat_template(
        messages + [{"role": "assistant", "content": sentinel}],
        tokenize=False,
        add_generation_prompt=False,
    )
    if not completed_probe.startswith(prefix):
        raise ValueError(
            "student chat template does not preserve the multi-turn generation prompt as the prefix of a completed assistant turn"
        )
    probe_completion = completed_probe[len(prefix) :]
    if probe_completion.count(sentinel) != 1:
        raise ValueError(
            "student chat template did not preserve the assistant suffix sentinel"
        )
    _, turn_suffix = probe_completion.split(sentinel, 1)
    completion = response + turn_suffix
    return (prefix, completion)


def restore_local_tokenizer_artifacts(
    model_source: str | Path, saved_files: List[str]
) -> Dict[str, List[str]]:
    """Keep a local student's tokenizer files byte-identical after saving.

    ``save_pretrained`` may reserialize a fast tokenizer and even emit a new
    standalone chat-template file.  That can make a trained checkpoint use a
    different tokenizer artifact from its base checkpoint despite sharing the
    same in-memory tokenizer.  When the model source is a local directory,
    restore every tokenizer file that ``save_pretrained`` emitted from the
    pinned source and remove emitted files that were absent there.
    """
    source = Path(model_source)
    if not source.is_dir():
        return {"restored": [], "removed_generated": []}
    restored: List[str] = []
    removed: List[str] = []
    for saved_file in saved_files:
        destination = Path(saved_file)
        original = source / destination.name
        if original.is_file():
            shutil.copy2(original, destination)
            restored.append(destination.name)
        elif destination.exists():
            destination.unlink()
            removed.append(destination.name)
    return {"restored": sorted(restored), "removed_generated": sorted(removed)}


class PairDataset(Dataset):
    def __init__(
        self,
        path: str,
        tokenizer,
        max_len: int,
        limit: int = 0,
        loss_span: str = "full",
    ):
        self.rows: List[Dict[str, Any]] = []
        skipped = 0
        with open(path, encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                if line.strip():
                    row = json.loads(line)
                    prompt = row.get("prompt")
                    messages = row.get("messages")
                    has_prompt = isinstance(prompt, str) and bool(prompt.strip())
                    has_messages = isinstance(messages, list) and bool(messages)
                    if has_prompt == has_messages:
                        raise ValueError(
                            f"{path}:{line_no}: require exactly one of prompt or messages"
                        )
                    if has_messages and (
                        not all(
                            (
                                isinstance(message, dict)
                                and isinstance(message.get("role"), str)
                                and isinstance(message.get("content"), str)
                                for message in messages
                            )
                        )
                    ):
                        raise ValueError(f"{path}:{line_no}: malformed messages")
                    if (
                        not isinstance(row.get("response"), str)
                        or not row["response"].strip()
                    ):
                        raise ValueError(
                            f"{path}:{line_no}: missing/non-string response"
                        )
                    weight = float(row.get("weight", 1.0))
                    if not math.isfinite(weight) or weight < 0:
                        raise ValueError(f"{path}:{line_no}: invalid weight {weight!r}")
                    row["weight"] = weight
                    self.rows.append(row)
        random.Random(17).shuffle(self.rows)
        if limit:
            self.rows = self.rows[:limit]
        self.tok = tokenizer
        self.max_len = max_len
        self.skipped = skipped
        self.loss_span = loss_span

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        response = r["response"] if "messages" in r else r["response"].strip()
        if "messages" in r:
            prefix, completion = render_message_training_text(
                self.tok, r["messages"], response
            )
        else:
            prefix, completion = render_chat_training_text(
                self.tok, r["prompt"], response
            )
        prefix_ids = self.tok(prefix, add_special_tokens=False)["input_ids"]
        resp_ids = self.tok(completion, add_special_tokens=False)["input_ids"]
        ids = prefix_ids + resp_ids
        labels = [-100] * len(prefix_ids) + list(resp_ids)
        w = float(r["weight"])
        weights = [0.0 if label == -100 else w for label in labels]
        if len(ids) > self.max_len:
            overflow = len(ids) - self.max_len
            try:
                first_supervised = next(
                    (index for index, label in enumerate(labels) if label != -100)
                )
            except StopIteration as exc:
                raise ValueError(f"row {idx} has no supervised target tokens") from exc
            if overflow > first_supervised:
                supervised_tokens = sum((label != -100 for label in labels))
                raise ValueError(
                    f"row {idx} target cannot fit max_len={self.max_len}: {supervised_tokens} supervised tokens would be truncated"
                )
            ids = ids[overflow:]
            labels = labels[overflow:]
            weights = weights[overflow:]
        return {"input_ids": ids, "labels": labels, "weights": weights}


class Collator:
    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, feats: List[Dict[str, List[int]]]) -> Dict[str, torch.Tensor]:
        maxlen = max((len(f["input_ids"]) for f in feats))
        input_ids, labels, attn, weights = ([], [], [], [])
        for f in feats:
            if "weights" not in f:
                raise ValueError(
                    "missing 'weights' in collator input; set TrainingArguments(remove_unused_columns=False)"
                )
            if not len(f["input_ids"]) == len(f["labels"]) == len(f["weights"]):
                raise ValueError(
                    "input_ids, labels, and weights must have identical lengths"
                )
            pad = maxlen - len(f["input_ids"])
            input_ids.append(f["input_ids"] + [self.pad_id] * pad)
            labels.append(f["labels"] + [-100] * pad)
            attn.append([1] * len(f["input_ids"]) + [0] * pad)
            weights.append(f["weights"] + [0.0] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
            "weights": torch.tensor(weights, dtype=torch.float),
        }


class CompletionTrainer(Trainer):
    """Mean cross-entropy on completion tokens, scaled by each row's loss weight."""

    def __init__(self, *args, target_only_logits: bool = False, **kwargs):
        self.target_only_logits = target_only_logits
        super().__init__(*args, **kwargs)
        self.model_accepts_loss_kwargs = False

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs["labels"]
        if "weights" not in inputs:
            raise ValueError("training batch is missing required 'weights'")
        weights = inputs["weights"]
        model_kwargs = {
            "input_ids": inputs["input_ids"],
            "attention_mask": inputs["attention_mask"],
        }
        target_only_logits = bool(getattr(self, "target_only_logits", False))
        if target_only_logits:
            supervised = labels != -100
            if not supervised.any(dim=1).all():
                raise ValueError(
                    "target-only logits require a supervised target in every row"
                )
            sequence_length = labels.shape[1]
            first_supervised = min(
                (
                    int(torch.nonzero(row, as_tuple=False)[0].item())
                    for row in supervised
                )
            )
            model_kwargs["logits_to_keep"] = min(
                sequence_length, sequence_length - first_supervised + 1
            )
        outputs = model(**model_kwargs)
        logits = outputs.logits[..., :-1, :].contiguous()
        if target_only_logits:
            labels = labels[..., -logits.shape[-2] :].contiguous()
            weights = weights[..., -logits.shape[-2] :].contiguous()
        else:
            labels = labels[..., 1:].contiguous()
            weights = weights[..., 1:].contiguous()
        loss = torch.nn.functional.cross_entropy(
            logits.view(-1, logits.size(-1)), labels.view(-1), reduction="none"
        ).view(labels.size())
        mask = (labels != -100).float()
        token_count = mask.sum()
        weighted_mask = mask * weights
        effective_weight = weighted_mask.sum()
        if (
            not torch.isfinite(effective_weight)
            or effective_weight.detach().item() <= 0
        ):
            raise ValueError(
                "batch has zero/non-finite effective completion-token weight; refusing a silent no-op update"
            )
        # Normalize by the unweighted token count, so that with one sequence per
        # micro-batch a row weight multiplies that sequence's mean token loss.
        # With unit weights this is the ordinary mean token loss.
        loss = (loss * weighted_mask).sum() / token_count
        if not torch.isfinite(loss):
            raise ValueError("non-finite weighted SFT loss")
        return (loss, outputs) if return_outputs else loss


def select_gradient_smoke_batch(
    trainer: CompletionTrainer, selection: str
) -> tuple[Dict[str, torch.Tensor], int | List[int] | None]:
    """Select a normal batch or a conservative synthetic memory-stress batch."""
    if selection == "first":
        return (next(iter(trainer.get_train_dataloader())), None)
    if selection not in {"longest", "max_projection"}:
        raise ValueError(f"unsupported gradient smoke selection: {selection!r}")
    dataset = trainer.train_dataset
    if dataset is None or len(dataset) == 0:
        raise ValueError("gradient smoke selection requires a nonempty dataset")
    longest_index = -1
    longest_feature = None
    longest_length = -1
    earliest_index = -1
    earliest_feature = None
    earliest_supervised = math.inf
    for index in range(len(dataset)):
        feature = dataset[index]
        length = len(feature["input_ids"])
        if length > longest_length:
            longest_index = index
            longest_feature = feature
            longest_length = length
        try:
            first_supervised = next(
                (
                    position
                    for position, label in enumerate(feature["labels"])
                    if label != -100
                )
            )
        except StopIteration as exc:
            raise ValueError(
                f"gradient smoke dataset row {index} has no supervised target"
            ) from exc
        if first_supervised < earliest_supervised:
            earliest_index = index
            earliest_feature = feature
            earliest_supervised = first_supervised
    if longest_feature is None:
        raise ValueError("failed to select a longest gradient-smoke row")
    micro_batch_size = int(
        getattr(getattr(trainer, "args", None), "per_device_train_batch_size", 1)
    )
    if micro_batch_size < 1:
        raise ValueError("gradient-smoke microbatch must be positive")
    if selection == "longest":
        return (
            trainer.data_collator([longest_feature] * micro_batch_size),
            longest_index,
        )
    if earliest_feature is None:
        raise ValueError("failed to select an earliest-target gradient-smoke row")
    features = [longest_feature]
    indices = [longest_index]
    if micro_batch_size > 1:
        features.append(earliest_feature)
        indices.append(earliest_index)
    while len(features) < micro_batch_size:
        offset = len(features) % 2
        features.append((longest_feature, earliest_feature)[offset])
        indices.append((longest_index, earliest_index)[offset])
    return (trainer.data_collator(features), indices)


def materialize_optimizer_state_for_smoke(trainer: CompletionTrainer) -> None:
    """Allocate fused-Adam state before a memory-stress smoke pass.

    Adam state is created lazily on the first optimizer step. A pre-optimizer
    backward can therefore understate formal-training memory by tens of GiB.
    This helper is used only by smoke-only processes because it intentionally
    performs and discards one parameter update.
    """
    trainer.create_optimizer_and_scheduler(num_training_steps=1)
    batch = trainer._prepare_inputs(next(iter(trainer.get_train_dataloader())))
    trainer.model.zero_grad(set_to_none=True)
    loss = trainer.compute_loss(trainer.model, batch)
    loss.backward()
    trainer.optimizer.step()
    trainer.lr_scheduler.step()
    trainer.optimizer.zero_grad(set_to_none=True)
    log.info("optimizer-resident smoke prelude passed: loss=%.6f", loss.detach().item())


def run_gradient_smoke_test(
    trainer: CompletionTrainer,
    selection: str = "first",
    *,
    optimizer_resident: bool = False,
) -> Dict[str, Any]:
    """Prove one actual dataloader batch has positive loss and gradients."""
    was_training = bool(trainer.model.training)
    trainer.model.train()
    if optimizer_resident:
        materialize_optimizer_state_for_smoke(trainer)
    batch, dataset_index = select_gradient_smoke_batch(trainer, selection)
    batch = trainer._prepare_inputs(batch)
    sequence_length = int(batch["input_ids"].shape[1])
    supervised_tokens = int((batch["labels"] != -100).sum().item())
    first_supervised = min(
        (
            int(torch.nonzero(row != -100, as_tuple=False)[0].item())
            for row in batch["labels"]
        )
    )
    logits_to_keep = sequence_length - first_supervised + 1
    projected_logit_positions = int(batch["input_ids"].shape[0]) * logits_to_keep
    log.info(
        "gradient smoke batch: selection=%s dataset_index=%s sequence_length=%d supervised_tokens=%d projected_logit_positions=%d",
        selection,
        dataset_index,
        sequence_length,
        supervised_tokens,
        projected_logit_positions,
    )
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    try:
        trainer.model.zero_grad(set_to_none=True)
        loss = trainer.compute_loss(trainer.model, batch)
        loss.backward()
        grad_sq = torch.zeros((), device=loss.device, dtype=torch.float32)
        for param in trainer.model.parameters():
            if param.requires_grad and param.grad is not None:
                grad_sq += param.grad.detach().float().pow(2).sum()
        grad_norm = grad_sq.sqrt()
        if not torch.isfinite(loss) or loss.detach().item() <= 0:
            raise RuntimeError(
                f"gradient smoke test produced invalid loss={loss.detach().item()}"
            )
        if not torch.isfinite(grad_norm) or grad_norm.detach().item() <= 0:
            raise RuntimeError(
                f"gradient smoke test produced invalid grad_norm={grad_norm.detach().item()}"
            )
        log.info(
            "gradient smoke passed: loss=%.6f grad_norm=%.6f effective_batch=%d",
            loss.detach().item(),
            grad_norm.detach().item(),
            batch["input_ids"].shape[0],
        )
        trainer.model.zero_grad(set_to_none=True)
        metrics: Dict[str, float | int | str | None] = {
            "loss": float(loss.detach().item()),
            "grad_norm": float(grad_norm.detach().item()),
            "effective_batch": int(batch["input_ids"].shape[0]),
            "sequence_length": sequence_length,
            "supervised_tokens": supervised_tokens,
            "selection": selection,
            "dataset_index": dataset_index,
            "optimizer_resident": optimizer_resident,
            "projected_logit_positions": projected_logit_positions,
            "gradient_smoke_train_mode": True,
            "forward_backward_seconds": time.perf_counter() - started,
        }
        if torch.cuda.is_available():
            metrics["peak_memory_allocated_bytes"] = int(
                torch.cuda.max_memory_allocated()
            )
            metrics["peak_memory_reserved_bytes"] = int(
                torch.cuda.max_memory_reserved()
            )
        return metrics
    finally:
        trainer.model.train(was_training)


def main():
    import argparse
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments

    p = argparse.ArgumentParser(
        description="Full-parameter context distillation on ordinary prompts"
    )
    p.add_argument("--data", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=float, default=1)
    p.add_argument("--max-len", type=int, default=8192)
    p.add_argument("--save-steps", type=int, default=100)
    p.add_argument("--resume-from-checkpoint")
    p.add_argument("--seed", type=int, default=17)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO)
    if Path(args.out, "final").exists():
        raise FileExistsError("Final checkpoint already exists")
    tok = AutoTokenizer.from_pretrained(args.model)
    ds = PairDataset(args.data, tok, args.max_len)
    if not len(ds):
        raise ValueError("Empty training data")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    targs = TrainingArguments(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        learning_rate=1e-5,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=64,
        bf16=True,
        logging_steps=5,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=1,
        report_to=[],
        seed=args.seed,
        accelerator_config={"use_seedable_sampler": False},
        optim="adamw_torch_fused",
        max_grad_norm=1.0,
        dataloader_num_workers=2,
        remove_unused_columns=False,
    )
    trainer = CompletionTrainer(
        model=model,
        args=targs,
        train_dataset=ds,
        data_collator=Collator(
            tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        ),
        target_only_logits=True,
    )
    smoke = run_gradient_smoke_test(trainer, selection="longest")
    result = trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    model.config.use_cache = True
    out = Path(args.out) / "final"
    trainer.save_model(str(out))
    files = tok.save_pretrained(str(out))
    restore_local_tokenizer_artifacts(args.model, list(files))
    audit = dict(
        data_sha256=sha256_file(args.data),
        rows=len(ds),
        optimizer_updates=trainer.state.global_step,
        seed=args.seed,
        gradient_smoke=smoke,
        metrics=result.metrics,
    )
    Path(args.out, "training_audit.json").write_text(json.dumps(audit, indent=2) + "\n")


if __name__ == "__main__":
    main()
