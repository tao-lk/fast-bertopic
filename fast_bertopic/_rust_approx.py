"""Rust-backed streaming approximate distribution for large document corpora."""

from __future__ import annotations

import math
import os
import tempfile
from typing import List, Optional, Sequence, Tuple

import numpy as np
from tqdm import tqdm


def _available_memory_bytes() -> Optional[int]:
    from fast_bertopic.cluster._rust_probability import _available_memory_bytes as available

    return available()


def approx_memory_limit_bytes() -> int:
    """Return the byte budget for one in-memory approximate distribution call."""
    configured = os.environ.get("BERTOPIC_APPROX_MEMORY_LIMIT")
    if configured:
        try:
            value = int(configured)
            if value > 0:
                return value
        except ValueError:
            pass
    available = _available_memory_bytes()
    if available:
        return max(64 * 1024 * 1024, int(available * 0.25))
    return 1024 * 1024 * 1024


def estimate_corpus_memory(
    documents: Sequence[str],
    n_topics: int,
    calculate_tokens: bool,
) -> int:
    """Estimate the peak memory of the non-streaming token and output path."""
    n_docs = len(documents)
    if n_docs == 0:
        return 0
    sample_limit = 64
    step = max(1, n_docs // sample_limit)
    sampled = 0
    raw_bytes = 0
    token_count = 0
    token_chars = 0
    for index in range(0, n_docs, step):
        if hasattr(documents, "iloc"):
            text = documents.iloc[index]
        else:
            text = documents[index]
        if not isinstance(text, str):
            text = str(text) if text is not None else ""
        sampled += 1
        raw_bytes += len(text.encode("utf-8", "ignore"))
        whitespace_tokens = text.split()
        non_ascii = sum(1 for ch in text if ord(ch) > 127)
        token_count += max(len(whitespace_tokens), (non_ascii + 1) // 2)
        if whitespace_tokens:
            token_chars += sum(len(token) for token in whitespace_tokens)
    if sampled == 0:
        return 0
    scale = float(n_docs) / float(sampled)
    raw_bytes = int(raw_bytes * scale)
    token_count = int(token_count * scale)
    avg_token_chars = token_chars / max(1, token_count)
    # Document strings, token strings, temporary Rust token vectors, and output.
    peak = (
        n_docs * 64
        + raw_bytes * 2
        + token_count * (80 + int(avg_token_chars))
        + n_docs * int(n_topics) * 8
    )
    if calculate_tokens:
        peak += token_count * int(n_topics) * 8
    return int(peak)


def should_stream_approximate(
    documents: Sequence[str],
    n_topics: int,
    calculate_tokens: bool,
) -> bool:
    """Decide whether the corpus should be consumed through the streaming path."""
    if len(documents) == 0 or int(n_topics) <= 0:
        return False
    return estimate_corpus_memory(documents, n_topics, calculate_tokens) > approx_memory_limit_bytes()


def approximate_chunk_size(batch_size: Optional[int]) -> int:
    """Return the document chunk size for one streaming Rust call."""
    if batch_size is not None:
        try:
            value = int(batch_size)
            if value > 0:
                return value
        except (TypeError, ValueError):
            pass
    configured = os.environ.get("BERTOPIC_APPROX_CHUNK")
    if configured:
        try:
            value = int(configured)
            if value > 0:
                return value
        except ValueError:
            pass
    return 1000


def approximate_distribution_streamed(
    documents: Sequence[str],
    vectorizer,
    vocab: dict,
    idf: np.ndarray,
    topic_matrix: np.ndarray,
    window: int,
    stride: int,
    min_similarity: float,
    padding: bool,
    reduce_frequent_words: bool,
    lowercase: bool,
    calculate_tokens: bool,
    chunk_size: int,
    verbose: bool,
) -> Tuple[np.ndarray, Optional[List[np.ndarray]]]:
    """Process corpus chunks into memory-mapped topic distributions."""
    from fast_bertopic import _core

    n_docs = len(documents)
    n_topics = int(topic_matrix.shape[0])
    engine = _core.ApproximateEngine(
        vocab,
        idf,
        topic_matrix,
        int(window),
        int(stride),
        float(min_similarity),
        bool(padding),
        bool(reduce_frequent_words),
        bool(lowercase),
        bool(calculate_tokens),
    )

    fd, output_path = tempfile.mkstemp(prefix="bertopic_approx_", suffix=".npy")
    os.close(fd)
    distributions = np.lib.format.open_memmap(
        output_path,
        mode="w+",
        dtype=np.float64,
        shape=(n_docs, n_topics),
    )

    token_file = None
    token_path = None
    token_rows: List[int] = []
    if calculate_tokens:
        fd, token_path = tempfile.mkstemp(prefix="bertopic_approx_tokens_", suffix=".bin")
        token_file = os.fdopen(fd, "wb")

    analyzer = vectorizer.build_tokenizer()
    chunk_size = max(1, int(chunk_size))
    n_chunks = math.ceil(n_docs / chunk_size)
    try:
        for chunk_index in tqdm(range(n_chunks), disable=not verbose):
            start = chunk_index * chunk_size
            end = min(start + chunk_size, n_docs)
            doc_set = documents[start:end]
            tokens = [analyzer(document) for document in doc_set]
            batch_dist, batch_tokens = engine.process_chunk(tokens)
            distributions[start:end] = np.asarray(batch_dist, dtype=np.float64)
            if calculate_tokens:
                for token_array in batch_tokens:
                    array = np.asarray(token_array, dtype=np.float64)
                    rows = int(array.shape[0])
                    if rows > 0 and n_topics > 0:
                        array.tofile(token_file)
                    token_rows.append(rows)
                del batch_tokens
            del tokens, doc_set, batch_dist
        distributions.flush()
    finally:
        if token_file is not None:
            token_file.close()

    if not calculate_tokens:
        return distributions, None

    total_rows = int(sum(token_rows))
    if total_rows == 0:
        return distributions, [np.zeros((0, n_topics), dtype=np.float64) for _ in token_rows]

    token_memmap = np.memmap(
        token_path,
        dtype=np.float64,
        mode="r+",
        shape=(total_rows, n_topics),
    )
    token_distributions: List[np.ndarray] = []
    offset = 0
    for rows in token_rows:
        token_distributions.append(token_memmap[offset : offset + rows])
        offset += rows
    return distributions, token_distributions