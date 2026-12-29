#!/usr/bin/env bash
set -euo pipefail

base="https://huggingface.co/datasets/sentence-transformers/msmarco-hard-negatives/resolve/main"
data_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/data/msmarco-hard-negatives"
mkdir -p -- "$data_dir"
cd -- "$data_dir"

download() {
    local file=$1
    local checksum=$2
    if [[ -f "$file" ]]; then
        printf '%s  %s\n' "$checksum" "$file" | sha256sum --check
        return
    fi

    # Keep the partial file for a later retry. Never unpack the score dictionary.
    curl --fail --location --show-error --silent --retry 4 --retry-delay 3 \
        --connect-timeout 30 --speed-limit 1024 --speed-time 120 \
        --continue-at - --output "$file.part" "$base/$file"
    printf '%s  %s\n' "$checksum" "$file.part" | sha256sum --check
    mv -- "$file.part" "$file"
}

download msmarco-hard-negatives.jsonl.gz \
    030b93a3902b5bb78399331383c5de3b6190c886499336d234812ecf2ae9b6b6
download cross-encoder-ms-marco-MiniLM-L-6-v2-scores.pkl.gz \
    fb8df2743eae4d03ca5c93224fd93a84ac0304c6b2a6507439b33bdd1a61f0ad
