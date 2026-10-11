#!/usr/bin/env python3
"""Build teacher inputs for fixed-state OPD without altering sampled tokens."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch


def _chat(value: Any, *, row_index: int) -> list[dict[str, str]]:
    if not isinstance(value, (list, np.ndarray)):
        raise TypeError(
            f"teacher_prompt[{row_index}] must be a list or numpy array, "
            f"got {type(value)}"
        )
    chat = list(value)
    if not chat or not all(isinstance(message, dict) for message in chat):
        raise ValueError(f"teacher_prompt[{row_index}] is empty or malformed")
    return chat


def build_teacher_prompt_inputs(
    data: Any,
    tokenizer: Any,
    *,
    max_prompt_length: int,
) -> dict[str, torch.Tensor]:
    """Tokenize privileged prefixes and append the exact student response IDs.

    The student responses are never decoded or re-tokenized. This is important:
    token-level OPD must compare teacher and student probabilities for precisely
    the response-token identities sampled by the student.
    """
    if max_prompt_length <= 0:
        raise ValueError("teacher max_prompt_length must be positive")
    if "teacher_prompt" not in data.non_tensor_batch:
        raise KeyError("teacher_prompt is required for separate-prompt OPD")
    if "raw_prompt" not in data.non_tensor_batch:
        raise KeyError("raw_prompt is required to audit student/teacher separation")

    responses = data.batch["responses"]
    response_length = responses.shape[-1]
    response_attention = data.batch["attention_mask"][:, -response_length:]
    device = responses.device
    dtype = responses.dtype
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        raise ValueError("teacher tokenizer has no pad_token_id")

    prefix_ids = []
    prefix_attention = []
    for index, teacher_value in enumerate(data.non_tensor_batch["teacher_prompt"]):
        teacher_chat = _chat(teacher_value, row_index=index)
        student_chat = _chat(
            data.non_tensor_batch["raw_prompt"][index], row_index=index
        )
        if teacher_chat == student_chat:
            raise ValueError(
                f"teacher_prompt[{index}] equals the ordinary student prompt"
            )
        ids = tokenizer.apply_chat_template(
            teacher_chat, add_generation_prompt=True, tokenize=True
        )
        if isinstance(ids, torch.Tensor):
            ids = ids.reshape(-1).tolist()
        ids = list(ids)
        if len(ids) > max_prompt_length:
            raise ValueError(
                f"teacher_prompt[{index}] has {len(ids)} tokens, exceeding "
                f"the fail-closed maximum {max_prompt_length}"
            )
        padding = max_prompt_length - len(ids)
        prefix_ids.append([pad_id] * padding + ids)
        prefix_attention.append([0] * padding + [1] * len(ids))

    teacher_prefix_ids = torch.tensor(prefix_ids, dtype=dtype, device=device)
    teacher_prefix_attention = torch.tensor(
        prefix_attention, dtype=response_attention.dtype, device=device
    )
    teacher_responses = responses.clone()
    input_ids = torch.cat([teacher_prefix_ids, teacher_responses], dim=-1)
    attention_mask = torch.cat([teacher_prefix_attention, response_attention], dim=-1)
    position_ids = torch.clamp(torch.cumsum(attention_mask, dim=-1) - 1, min=0)

    # This assertion guards the scientific contract, not just tensor shape.
    if not torch.equal(input_ids[:, -response_length:], responses):
        raise RuntimeError("teacher input changed the sampled response token IDs")
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "position_ids": position_ids,
        "responses": teacher_responses,
    }
