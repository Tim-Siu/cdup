"""Validate all OPCD prefixes before allocating training resources."""

import argparse
import json
import numpy as np
import pandas as pd
from transformers import AutoTokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--rows", type=int, required=True)
    parser.add_argument("--student-limit", type=int, required=True)
    parser.add_argument("--teacher-limit", type=int, required=True)
    args = parser.parse_args()
    frame = pd.read_parquet(args.data)
    if len(frame) != args.rows:
        raise ValueError("Prefix row count differs from the requested allocation")
    if {"response", "responses", "target", "target_action", "selected_action"} & set(
        frame.columns
    ):
        raise ValueError("OPCD prefixes must not carry fixed target responses")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    maxima = {"prompt": 0, "teacher_prompt": 0}
    for row in frame.to_dict("records"):
        chats = {
            key: list(row[key]) if isinstance(row[key], np.ndarray) else row[key]
            for key in maxima
        }
        if chats["prompt"] == chats["teacher_prompt"]:
            raise ValueError("Missing teacher experience")
        for key, limit in [
            ("prompt", args.student_limit),
            ("teacher_prompt", args.teacher_limit),
        ]:
            ids = tokenizer.apply_chat_template(
                chats[key], tokenize=True, add_generation_prompt=True
            )
            if len(ids) > limit:
                raise ValueError(
                    f"{key} has {len(ids)} tokens, exceeding {limit}; no rows were removed"
                )
            maxima[key] = max(maxima[key], len(ids))
    print(json.dumps(dict(rows=len(frame), maximum_tokens=maxima)))


if __name__ == "__main__":
    main()
