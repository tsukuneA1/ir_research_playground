"""Build a resumable SPLADE-v3 impact index from the MS MARCO passages."""

import fcntl
import os
import shutil
import sys
from itertools import islice
from pathlib import Path

import jnius_config

# Keep the JVM within the WSL memory budget, including Lucene's indexing buffers.
jnius_config.add_options("-Xmx2g", "-XX:ActiveProcessorCount=2")
from pyserini.pyclass import autoclass

BATCH_SIZE = 100_000
SHARD_COUNTS = (1_000_000,) * 8 + (841_823,)
TOTAL_DOCS = sum(SHARD_COUNTS)


def document_count(path):
    reader = autoclass("io.anserini.index.IndexReaderUtils").getReader(str(path))
    try:
        return reader.numDocs()
    finally:
        reader.close()


def index_batch(source, target, threads):
    # Pyserini's Lucene CLI uses this entry point. Calling it directly avoids
    # fetching the remote catalog of prebuilt indexes.
    autoclass("io.anserini.index.IndexCollection").main([
        "-collection", "JsonVectorCollection",
        "-input", str(source),
        "-index", str(target),
        "-generator", "DefaultLuceneDocumentGenerator",
        "-threads", str(threads),
        "-impact",
        "-pretokenized",
    ])


def append_batch(partial, batch, expected):
    directory = autoclass("org.apache.lucene.store.FSDirectory")
    java_file = autoclass("java.io.File")
    config = autoclass("org.apache.lucene.index.IndexWriterConfig")()
    config.setMergePolicy(autoclass("org.apache.lucene.index.NoMergePolicy").INSTANCE)
    config.setCommitOnClose(False)
    dest = directory.open(java_file(str(partial)).toPath())
    source = directory.open(java_file(str(batch)).toPath())
    try:
        writer = autoclass("org.apache.lucene.index.IndexWriter")(dest, config)
        try:
            writer.addIndexes(source)
            if writer.getDocStats().numDocs != expected:
                raise RuntimeError(f"Expected {expected:,} documents after append")
            writer.commit()
        finally:
            writer.close()
    finally:
        source.close()
        dest.close()


def build(docs_dir, output, threads):
    shards = [docs_dir / f"docs{i:02}.jsonl" for i in range(len(SHARD_COUNTS))]
    for shard in shards:
        if not shard.is_file() or not shard.stat().st_size:
            raise FileNotFoundError(f"Missing or empty shard: {shard}")

    if output.exists():
        raise FileExistsError(f"Index already exists: {output}")
    partial = output.with_suffix(".partial")
    work = output.with_suffix(".batch")
    committed = document_count(partial) if list(partial.glob("segments_*")) else 0
    if committed > TOTAL_DOCS:
        raise RuntimeError(f"Unexpected document count in {partial}: {committed:,}")
    print(f"Starting at {committed:,}/{TOTAL_DOCS:,} documents with {threads} threads")

    seen = 0
    for shard, count in zip(shards, SHARD_COUNTS, strict=True):
        end = seen + count
        if end <= committed:
            seen = end
            continue

        with shard.open("rb") as records:
            if seen < committed:
                for _ in islice(records, committed - seen):
                    seen += 1
            while seen < end:
                # Anserini distributes files, so each worker needs a separate input.
                if work.exists():
                    shutil.rmtree(work)
                inputs = work / "input"
                inputs.mkdir(parents=True)
                size = min(BATCH_SIZE, end - seen)
                for worker in range(threads):
                    limit = (size + worker) // threads
                    if limit == 0:
                        continue
                    with (inputs / f"part{worker}.jsonl").open("wb") as part:
                        part.writelines(islice(records, limit))
                batch = work / "index"
                index_batch(inputs, batch, threads)
                if document_count(batch) != size:
                    raise RuntimeError(f"Incomplete batch at document {seen:,}")
                append_batch(partial, batch, seen + size)
                seen += size
                print(f"Committed {seen:,}/{TOTAL_DOCS:,} documents")
                shutil.rmtree(work)
            if records.read(1):
                raise RuntimeError(f"Too many documents in {shard}")

    if seen != TOTAL_DOCS or document_count(partial) != TOTAL_DOCS:
        raise RuntimeError(f"Expected {TOTAL_DOCS:,} documents, found {seen:,}")
    partial.rename(output)
    print(f"Index ready: {output}")


if __name__ == "__main__":
    docs_dir, output = map(Path, sys.argv[1:])
    threads = int(os.getenv("THREADS", "2"))
    if not 1 <= threads <= 4:
        raise SystemExit("THREADS must be between 1 and 4")
    with output.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        build(docs_dir, output, threads)
