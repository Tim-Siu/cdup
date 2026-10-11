#!/usr/bin/env bash
set -euo pipefail
: "${BENCHMARK:?Set BENCHMARK to alfworld, webshop, or scienceworld}"
: "${OUT:?Set OUT to a new evaluation directory}"
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
[[ ! -e "$OUT" ]] || { echo "Output already exists: $OUT" >&2; exit 2; }
common=(--max-steps 30 --history-length 5 --seed 1000 --temperature 0.4 --max-completion-tokens 512)
case "$BENCHMARK" in
  scienceworld)
    teacher=()
    if [[ -n ${TEACHER_MODEL:-} ]]; then
      teacher=(--context-router scienceworld --teacher-model "$TEACHER_MODEL" --experience "$ROOT/configs/scienceworld_${TEACHER_MODEL}_context.json")
    fi
    python -m cdup.evaluation.scienceworld --manifest configs/scienceworld_test.json \
      --rounds 3 --env-num 32 --out-dir "$OUT" "${common[@]}" "${teacher[@]}"
    ;;
  webshop)
    teacher=()
    [[ -z ${TEACHER_MODEL:-} ]] || teacher=(--teacher-model "$TEACHER_MODEL")
    python -m cdup.evaluation.webshop --goal-manifest configs/webshop_test.json \
      --goal-count 128 --env-num 128 --test-times 3 --use-small \
      --prompt-format "${WEBSHOP_PROMPT:-spark}" --log-dir "$OUT" \
      "${common[@]}" "${teacher[@]}"
    ;;
  alfworld)
    : "${ALFWORLD_DATA:?Set ALFWORLD_DATA to the installed benchmark assets}"
    test -d "$ALFWORLD_DATA/json_2.1.1/valid_seen"
    teacher=()
    [[ -z ${TEACHER_MODEL:-} ]] || teacher=(--teacher)
    for offset in 0 70; do
      python -m cdup.evaluation.alfworld --dataset eval_in_distribution \
        --env-num 70 --env-index-offset "$offset" --test-times 3 \
        --out-dir "$OUT/shard-$offset" "${common[@]}" "${teacher[@]}"
    done
    ;;
  *) echo "Unknown benchmark: $BENCHMARK" >&2; exit 2 ;;
esac
