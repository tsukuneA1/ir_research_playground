#!/usr/bin/env bash
set -euo pipefail

INDEXES_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "$INDEXES_DIR/../.." && pwd)"
DOCS_DIR="$PROJECT_DIR/dataset/msmarco/data/splade-v3/msmarco-passage-splade-v3"
INDEX_DIR="$INDEXES_DIR/splade-v3"
PYTHON="$PROJECT_DIR/.venv/bin/python"

exec "$PYTHON" -u "$INDEXES_DIR/build_splade_v3_index.py" "$DOCS_DIR" "$INDEX_DIR"
