#!/usr/bin/env bash
set -euo pipefail

EXP_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname -- "$EXP_DIR")"
DOCS_DIR="$PROJECT_DIR/dataset/msmarco/data/splade-v3/msmarco-passage-splade-v3"
INDEX_DIR="$EXP_DIR/indexes/splade-v3"
PYTHON="$PROJECT_DIR/.venv/bin/python"

mkdir -p -- "$EXP_DIR/indexes"
exec "$PYTHON" -u "$EXP_DIR/build_splade_v3_index.py" "$DOCS_DIR" "$INDEX_DIR"
