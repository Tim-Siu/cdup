#!/usr/bin/env bash
# Install the exact upstream source revisions used by the benchmark adapters.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
mkdir -p "$ROOT/external"
checkout() {
  local url=$1 destination=$2 revision=$3
  if [[ ! -d "$destination" ]]; then
    git clone "$url" "$destination"
  fi
  [[ $(git -C "$destination" rev-parse HEAD) != "$revision" ]] || return 0
  [[ -z $(git -C "$destination" status --porcelain) ]] || {
    echo "Dependency has local modifications: $destination" >&2; exit 2;
  }
  git -C "$destination" checkout --detach "$revision"
}
checkout https://github.com/jinyangwu/SEED.git "$ROOT/external/SEED" 2cf2fadca3c5aba28da68e8e1405182ba8d90e6c
checkout https://github.com/thunlp/OPD.git "$ROOT/external/OPD" 4532fd35ccfdde82adc918b265e4c964534e83d1
for patch in "$ROOT"/patches/*.patch; do
  if git -C "$ROOT/external/OPD" apply --unidiff-zero --check "$patch" 2>/dev/null; then
    git -C "$ROOT/external/OPD" apply --unidiff-zero "$patch"
  else
    git -C "$ROOT/external/OPD" apply --unidiff-zero --reverse --check "$patch"
  fi
done
