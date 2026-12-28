#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DATA_DIR="${1:-$SCRIPT_DIR/data/splade-v3}"

CORPUS_URL="https://rgw.cs.uwaterloo.ca/pyserini/data"
QUERY_URL="https://raw.githubusercontent.com/castorini/eval/master/topics"

mkdir -p "$DATA_DIR"
cd "$DATA_DIR"

# SPLADE-v3 encoded documents
corpus=msmarco-passage-splade-v3
for shard in "$corpus"/docs{00..08}.jsonl; do
    if [[ ! -s "$shard" ]]; then
        wget -c "$CORPUS_URL/$corpus.tar"
        tar -xf "$corpus.tar"
        for source in "$corpus"/docs{00..08}.json.gz; do
            output="${source%.json.gz}.jsonl"
            if [[ ! -s "$output" ]]; then
                gzip -dc "$source" > "$output.part"
                mv "$output.part" "$output"
            fi
        done
        rm -- "$corpus.tar" "$corpus"/docs{00..08}.json.gz
        break
    fi
done

# SPLADE-v3 encoded queries (dev)
wget -c "$QUERY_URL/topics.msmarco-passage.dev-subset.splade-v3.tsv.gz"

# Original queries (dev)
wget -c "$QUERY_URL/topics.msmarco-passage.dev-subset.txt"

# Decompress queries
gzip -dc topics.msmarco-passage.dev-subset.splade-v3.tsv.gz \
    > topics.msmarco-passage.dev-subset.splade-v3.tsv

python3 "$SCRIPT_DIR/convert_splade_topics.py" \
    topics.msmarco-passage.dev-subset.splade-v3.tsv \
    topics.msmarco-passage.dev-subset.txt \
    topics.msmarco-passage.dev-subset.splade-v3.jsonl

rm -- topics.msmarco-passage.dev-subset.splade-v3.tsv.gz
