from __future__ import annotations
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import time
from examples.prompt_agent.local_vllm_alfworld import (
    LocalOpenAIAgent,
    extract_response_text,
    has_action_format,
)
from ..contexts.scienceworld import render_context

CONTEXT_VARIANTS = ("qwen", "llama")
PREFIX_CONTEXT_VARIANTS = ("llama",)


class ScienceWorldTeacher(LocalOpenAIAgent):
    """The ordinary one-sample policy plus the routed experience suffix."""

    def __init__(self, *, digest: Dict[str, Any], variant: str, **kwargs: Any):
        super().__init__(**kwargs)
        if variant not in CONTEXT_VARIANTS:
            raise ValueError(f"unsupported context variant: {variant}")
        self.digest = digest
        self.variant = variant

    def get_action(
        self, observation: str, *, prefix: Optional[List[Dict[str, Any]]] = None
    ) -> Tuple[str, bool, Optional[str]]:
        last_error: Optional[Exception] = None
        messages = build_messages(observation, self.digest, self.variant, prefix=prefix)
        for attempt in range(self.retries):
            try:
                request_kwargs: Dict[str, Any] = {
                    "model": self.model_name,
                    "messages": messages,
                    "temperature": self.temperature,
                    "max_completion_tokens": self.max_completion_tokens,
                    "n": 1,
                }
                if self.extra_body:
                    request_kwargs["extra_body"] = self.extra_body
                response = self.client.chat.completions.create(**request_kwargs)
                text = extract_response_text(response).strip()
                return (text, has_action_format(text), None)
            except Exception as exc:
                last_error = exc
                if attempt < self.retries - 1:
                    time.sleep(self.retry_delay)
        fallback = f"<think>The local inference request failed, so I will take a safe observation action.</think><action>{self.fallback_action}</action>"
        return (fallback, False, f"{type(last_error).__name__}: {last_error}")


def build_messages(prompt, digest, variant, *, prefix=None):
    return [
        {
            "role": "user",
            "content": prompt
            + "\n\n"
            + render_context(prompt, digest, variant, prefix=prefix),
        }
    ]


def load_digest(path):
    path = Path(path)
    return json.loads(path.read_text()), {
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()
    }
