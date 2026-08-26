#!/bin/bash
# Provenance: rebuild model/uniform-f12.mgw from its source and verify it is
# byte-identical to the vendored copy.
#
# Chain (all repos by the same author, Apache-2.0):
#   1. model/model-wide.mgw — the trained Q16.48 MicroGPT model inherited from
#      the public int-llm repo (commit 0b4b6d04eb3e9e969d125804a154309eed3be9de,
#      trained by src/microgpt_int.c's training path), carried unchanged through
#      int-llm-precision-ladder as its root model.mgw.
#      sha256 466cfe9dba7b888cdaa23dedf4b10351826795793448c8e95dcb0f7a61ed33eb
#   2. tools/mgw_precision.py quantize --fraction-bits 12 — uniform rounding of
#      every weight tensor onto the F12 fractional grid (tokenizer.uchars and
#      rng.state pass through untouched).  This is the exact tool and invocation
#      used by int-llm-precision-ladder's mcu-f12-microgpt spike.
#   3. model/uniform-f12.mgw — the result, the model this repo's SQL runs.
#      sha256 742cbd6d0b750bf3d164a23d97390171e3fe545ee9d87a2b0e843d3d8d1ae9f4
#
# Run from anywhere:  bash tools/rebuild_model.sh
set -euo pipefail
cd "$(dirname "$0")/.."

SRC_SHA=466cfe9dba7b888cdaa23dedf4b10351826795793448c8e95dcb0f7a61ed33eb
OUT_SHA=742cbd6d0b750bf3d164a23d97390171e3fe545ee9d87a2b0e843d3d8d1ae9f4

check() { # check <file> <expected-sha>
  local got
  if command -v sha256sum >/dev/null 2>&1; then
    got=$(sha256sum "$1" | awk '{print $1}')
  elif command -v shasum >/dev/null 2>&1; then
    got=$(shasum -a 256 "$1" | awk '{print $1}')
  else
    got=$(python3 -c \
      'import hashlib, sys; print(hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest())' \
      "$1")
  fi
  if [ "$got" != "$2" ]; then
    echo "MODEL_RESULT=FAIL ($1 sha256 $got, expected $2)"
    exit 1
  fi
}

check model/model-wide.mgw "$SRC_SHA"

MODEL_TMP_DIR=$(mktemp -d)
trap 'rm -rf "$MODEL_TMP_DIR"' EXIT
python3 tools/mgw_precision.py quantize \
  --input model/model-wide.mgw \
  --output "$MODEL_TMP_DIR/uniform-f12.mgw" \
  --fraction-bits 12
check "$MODEL_TMP_DIR/uniform-f12.mgw" "$OUT_SHA"

if ! cmp -s "$MODEL_TMP_DIR/uniform-f12.mgw" model/uniform-f12.mgw; then
  echo "MODEL_RESULT=FAIL (rebuilt file differs from vendored model/uniform-f12.mgw)"
  exit 1
fi
echo "MODEL_RESULT=PASS (uniform-f12.mgw reproduced byte-identically from model-wide.mgw)"
