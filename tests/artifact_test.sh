#!/bin/bash
# Verify that the standalone release artifact still embeds each development
# fragment byte-for-byte and has exactly one external model read.
set -euo pipefail
cd "$(dirname "$0")/.."

ARTIFACT_TMP_DIR=$(mktemp -d)
trap 'rm -rf "$ARTIFACT_TMP_DIR"' EXIT

extract_fragment() { # extract_fragment <source-path> <destination>
  local source_path=$1 destination=$2
  local begin="-- >>> BEGIN VERBATIM: $source_path >>>"
  local end="-- <<< END VERBATIM: $source_path <<<"

  awk -v begin="$begin" -v end="$end" '
    $0 == begin {
      if (inside || seen) exit 2
      seen = 1
      inside = 1
      next
    }
    $0 == end {
      if (!inside) exit 3
      inside = 0
      ended = 1
      next
    }
    inside { print }
    END {
      if (!seen || !ended || inside) exit 4
    }
  ' microgpt.sql > "$destination"
}

for source_path in sql/fp_parts.sql sql/model_loader.sql sql/inference.sql; do
  extracted="$ARTIFACT_TMP_DIR/$(basename "$source_path")"
  extract_fragment "$source_path" "$extracted"
  if ! cmp -s "$source_path" "$extracted"; then
    echo "ARTIFACT_RESULT=FAIL ($source_path differs from embedded copy)"
    diff -u "$source_path" "$extracted" || true
    exit 1
  fi
done

readfile_calls=$(grep -Eo 'readfile[[:space:]]*\(' microgpt.sql | wc -l | tr -d ' ')
if [ "$readfile_calls" -ne 1 ]; then
  echo "ARTIFACT_RESULT=FAIL (readfile calls=$readfile_calls, expected 1)"
  exit 1
fi

echo 'ARTIFACT_RESULT=PASS (fragments byte-identical, readfile calls=1)'
