from __future__ import annotations
import hashlib
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import time
from examples.prompt_agent.local_vllm_alfworld import (
    LocalOpenAIAgent,
    extract_response_text,
    has_action_format,
)
from ..contexts.templates import build_augmented_messages

CONTEXT_PLACEMENTS = ("none", "system", "user_prefix", "user_suffix")


def load_context(path: str | Path | None, placement: str) -> tuple[str, dict[str, Any]]:
    """Load one prompt artifact and return text plus stable provenance."""
    if placement not in CONTEXT_PLACEMENTS:
        raise ValueError(f"unsupported context placement: {placement}")
    if placement == "none":
        if path:
            raise ValueError("--context-file requires a non-'none' placement")
        return ("", {"placement": "none", "path": None, "sha256": None, "text": ""})
    if not path:
        raise ValueError(f"context placement {placement!r} requires a file")
    prompt_path = Path(path).resolve()
    raw = prompt_path.read_bytes()
    text = raw.decode("utf-8").strip()
    if not text:
        raise ValueError(f"context is empty: {prompt_path}")
    return (
        text,
        {
            "placement": placement,
            "path": str(prompt_path),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "text": text,
        },
    )


class ContextAgent(LocalOpenAIAgent):
    """The ordinary one-sample policy with a fixed prompt augmentation."""

    def __init__(
        self, *, context: str = "", context_placement: str = "none", **kwargs: Any
    ):
        super().__init__(**kwargs)
        if context_placement not in CONTEXT_PLACEMENTS:
            raise ValueError(f"unsupported context placement: {context_placement}")
        if bool(context) != (context_placement != "none"):
            raise ValueError("context text and placement are inconsistent")
        self.context = context
        self.context_placement = context_placement

    def get_action(self, observation: str) -> Tuple[str, bool, Optional[str]]:
        last_error: Optional[Exception] = None
        messages = build_augmented_messages(
            observation, self.context, self.context_placement
        )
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
