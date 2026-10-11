import unittest
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch
from transformers import Trainer
from cdup.training.sft import (
    Collator,
    PairDataset,
    CompletionTrainer,
    restore_local_tokenizer_artifacts,
)


class TinyTokenizer:
    pad_token_id = 0
    eos_token_id = 0

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        self.assertions = (tokenize, add_generation_prompt)
        prefix = "U:" + messages[0]["content"] + "\nA:"
        if add_generation_prompt:
            return prefix
        return prefix + messages[1]["content"] + "<EOT>"

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [1 + ord(char) % 10 for char in text]}


class TinyCausalLM(torch.nn.Module):
    def __init__(self, vocab_size: int = 11):
        super().__init__()
        self.embedding = torch.nn.Embedding(vocab_size, 8)
        self.head = torch.nn.Linear(8, vocab_size)

    def forward(self, input_ids, attention_mask=None):
        del attention_mask
        return SimpleNamespace(logits=self.head(self.embedding(input_ids)))


class TinyTailCausalLM(TinyCausalLM):
    def forward(self, input_ids, attention_mask=None, logits_to_keep=0):
        outputs = super().forward(input_ids, attention_mask)
        if logits_to_keep:
            outputs.logits = outputs.logits[:, -logits_to_keep:, :]
        return outputs


class WeightedSFTTests(unittest.TestCase):
    def test_dataset_refuses_to_truncate_supervised_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pairs.jsonl"
            path.write_text(
                json.dumps(
                    {
                        "messages": [{"role": "user", "content": "x"}],
                        "response": "target-too-long",
                    }
                )
                + "\n"
            )
            dataset = PairDataset(str(path), TinyTokenizer(), max_len=5)
            with self.assertRaisesRegex(
                ValueError, "supervised tokens would be truncated"
            ):
                dataset[0]

    def test_local_tokenizer_artifacts_are_restored_byte_exactly(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source"
            output = root / "output"
            source.mkdir()
            output.mkdir()
            (source / "tokenizer.json").write_bytes(b"pinned-tokenizer")
            (source / "tokenizer_config.json").write_bytes(b"pinned-config")
            (output / "tokenizer.json").write_bytes(b"reserialized-tokenizer")
            (output / "tokenizer_config.json").write_bytes(b"reserialized-config")
            generated = output / "chat_template.jinja"
            generated.write_text("generated")
            untouched = output / "config.json"
            untouched.write_text("model-config")
            audit = restore_local_tokenizer_artifacts(
                source,
                [
                    str(output / "tokenizer.json"),
                    str(output / "tokenizer_config.json"),
                    str(generated),
                ],
            )
            self.assertEqual(
                (output / "tokenizer.json").read_bytes(), b"pinned-tokenizer"
            )
            self.assertEqual(
                (output / "tokenizer_config.json").read_bytes(), b"pinned-config"
            )
            self.assertFalse(generated.exists())
            self.assertEqual(untouched.read_text(), "model-config")
            self.assertEqual(
                audit,
                {
                    "restored": ["tokenizer.json", "tokenizer_config.json"],
                    "removed_generated": ["chat_template.jinja"],
                },
            )

    def test_weighted_trainer_enables_gradient_accumulation_normalization(self):

        def fake_init(instance, *args, **kwargs):
            del args, kwargs
            instance.model_accepts_loss_kwargs = True

        with patch.object(Trainer, "__init__", new=fake_init):
            trainer = CompletionTrainer(model=object())
        self.assertFalse(trainer.model_accepts_loss_kwargs)

    def test_dataset_defaults_weights_to_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pairs.jsonl"
            path.write_text(json.dumps({"prompt": "p", "response": "r"}) + "\n")
            item = PairDataset(str(path), TinyTokenizer(), max_len=128)[0]
        supervised = [
            w for label, w in zip(item["labels"], item["weights"]) if label != -100
        ]
        self.assertTrue(supervised)
        self.assertEqual(set(supervised), {1.0})

    def test_dataset_uses_student_chat_template_turn_terminator(self):
        row = {"prompt": "p", "response": "<think>x</think><action>go</action>"}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pairs.jsonl"
            path.write_text(json.dumps(row) + "\n")
            item = PairDataset(str(path), TinyTokenizer(), max_len=256)[0]
        supervised_ids = [
            token
            for token, label in zip(item["input_ids"], item["labels"])
            if label != -100
        ]
        expected = TinyTokenizer()(row["response"] + "<EOT>")["input_ids"]
        self.assertEqual(supervised_ids, expected)

    def test_collator_refuses_removed_weights_column(self):
        collator = Collator(pad_id=0)
        with self.assertRaisesRegex(ValueError, "remove_unused_columns=False"):
            collator([{"input_ids": [1, 2], "labels": [-100, 2]}])

    def test_weighted_loss_is_nonzero_and_backpropagates(self):
        model = TinyCausalLM()
        inputs = Collator(pad_id=0)(
            [
                {
                    "input_ids": [1, 2, 3, 4],
                    "labels": [-100, -100, 3, 4],
                    "weights": [0.0, 0.0, 1.0, 0.5],
                }
            ]
        )
        loss = CompletionTrainer.compute_loss(None, model, inputs)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(loss.item(), 0.0)
        loss.backward()
        grad_norm = sum(
            (
                parameter.grad.abs().sum().item()
                for parameter in model.parameters()
                if parameter.grad is not None
            )
        )
        self.assertGreater(grad_norm, 0.0)

    def test_target_only_logits_matches_full_tail_loss(self):
        model = TinyTailCausalLM()
        inputs = Collator(pad_id=0)(
            [
                {
                    "input_ids": [1, 2, 3, 4, 5, 6],
                    "labels": [-100, -100, -100, 4, 5, 6],
                    "weights": [0.0, 0.0, 0.0, 1.0, 0.5, 1.0],
                }
            ]
        )
        full = CompletionTrainer.compute_loss(
            SimpleNamespace(target_only_logits=False), model, dict(inputs)
        )
        tail = CompletionTrainer.compute_loss(
            SimpleNamespace(target_only_logits=True), model, dict(inputs)
        )
        self.assertTrue(torch.allclose(full, tail))

    def test_zero_effective_weight_fails_closed(self):
        model = TinyCausalLM()
        inputs = Collator(pad_id=0)(
            [
                {
                    "input_ids": [1, 2, 3],
                    "labels": [-100, 2, 3],
                    "weights": [0.0, 0.0, 0.0],
                }
            ]
        )
        with self.assertRaisesRegex(ValueError, "zero/non-finite"):
            CompletionTrainer.compute_loss(None, model, inputs)

    def test_row_weight_scales_the_sequence_mean_loss(self):
        model = TinyCausalLM()

        def loss(weight):
            inputs = Collator(pad_id=0)(
                [
                    {
                        "input_ids": [1, 2, 3, 4],
                        "labels": [-100, -100, 3, 4],
                        "weights": [0.0, 0.0, weight, weight],
                    }
                ]
            )
            return CompletionTrainer.compute_loss(None, model, inputs)

        self.assertTrue(torch.allclose(loss(7.5), 7.5 * loss(1.0)))


if __name__ == "__main__":
    unittest.main()
