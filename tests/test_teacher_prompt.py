from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np
import torch

from cdup.training.teacher_prompt import build_teacher_prompt_inputs


class FakeTokenizer:
    pad_token_id = 0

    def apply_chat_template(self, chat, *, add_generation_prompt, tokenize):
        self.assertions = (add_generation_prompt, tokenize)
        # Encode the length of the augmented message into a deterministic,
        # non-pad prefix. Response IDs are supplied separately and unchanged.
        return [10, len(chat[0]["content"]), 11]


class TeacherPromptBatchTests(unittest.TestCase):
    def test_preserves_exact_response_tokens_and_alignment(self):
        data = SimpleNamespace(
            batch={
                "responses": torch.tensor([[21, 22, 23, 0], [31, 32, 0, 0]]),
                "attention_mask": torch.tensor(
                    [[0, 1, 1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1, 0, 0]]
                ),
            },
            non_tensor_batch={
                "raw_prompt": np.array(
                    [
                        [{"role": "user", "content": "ordinary-a"}],
                        [{"role": "user", "content": "ordinary-b"}],
                    ],
                    dtype=object,
                ),
                "teacher_prompt": np.array(
                    [
                        [{"role": "user", "content": "ordinary-a magic"}],
                        [{"role": "user", "content": "ordinary-b magic"}],
                    ],
                    dtype=object,
                ),
            },
        )
        built = build_teacher_prompt_inputs(data, FakeTokenizer(), max_prompt_length=5)
        self.assertEqual(tuple(built["input_ids"].shape), (2, 9))
        self.assertTrue(
            torch.equal(built["input_ids"][:, -4:], data.batch["responses"])
        )
        self.assertTrue(torch.equal(built["responses"], data.batch["responses"]))
        self.assertTrue(
            torch.equal(
                built["attention_mask"][:, -4:],
                data.batch["attention_mask"][:, -4:],
            )
        )

    def test_rejects_missing_or_unaugmented_teacher_prompt(self):
        base = {
            "batch": {
                "responses": torch.tensor([[21, 0]]),
                "attention_mask": torch.tensor([[1, 1, 1, 0]]),
            },
            "non_tensor_batch": {
                "raw_prompt": np.array(
                    [[{"role": "user", "content": "same"}]], dtype=object
                )
            },
        }
        with self.assertRaisesRegex(KeyError, "teacher_prompt"):
            build_teacher_prompt_inputs(
                SimpleNamespace(**base), FakeTokenizer(), max_prompt_length=4
            )
        base["non_tensor_batch"]["teacher_prompt"] = np.array(
            [[{"role": "user", "content": "same"}]], dtype=object
        )
        with self.assertRaisesRegex(ValueError, "equals"):
            build_teacher_prompt_inputs(
                SimpleNamespace(**base), FakeTokenizer(), max_prompt_length=4
            )


if __name__ == "__main__":
    unittest.main()
