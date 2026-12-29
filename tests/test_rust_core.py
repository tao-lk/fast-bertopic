import hdbscan
import numpy as np
import pytest
from hdbscan import HDBSCAN
from sklearn.feature_extraction.text import CountVectorizer
from umap import UMAP

from bertopic import BERTopic
from bertopic.cluster._rust_probability import all_points_membership_vectors


def build_model(monkeypatch=None, threshold=None):
    rng = np.random.default_rng(11)
    words = [f"term{i}" for i in range(48)]
    docs = []
    for index in range(90):
        length = int(rng.integers(4, 16))
        offset = (index % 4) * 10
        docs.append(" ".join(rng.choice(words[offset : offset + 12], size=length).tolist()))
    if monkeypatch is not None and threshold is not None:
        monkeypatch.setenv("BERTOPIC_PROBABILITY_MEMORY_LIMIT", str(threshold))
    model = BERTopic(
        embedding_model=None,
        umap_model=UMAP(
            n_components=4,
            n_neighbors=8,
            min_dist=0.0,
            random_state=42,
        ),
        hdbscan_model=HDBSCAN(min_cluster_size=8, prediction_data=True),
        vectorizer_model=CountVectorizer(lowercase=False),
        verbose=False,
    )
    embeddings = np.vstack(
        [rng.normal(loc=center * 3.0, scale=0.25, size=(22, 8)) for center in range(4)]
        + [rng.normal(0.0, 3.0, size=(2, 8))]
    )
    topics, probabilities = model.fit_transform(docs, embeddings=embeddings)
    return model, docs, topics, probabilities


def test_default_probabilities_use_rust_core_and_match_hdbscan():
    model, _, topics, probabilities = build_model()
    assert model.calculate_probabilities is True
    assert probabilities.ndim == 2
    assert probabilities.shape[0] == len(topics)
    clusterer = model.hdbscan_model
    native = hdbscan.all_points_membership_vectors(clusterer)
    rust = all_points_membership_vectors(clusterer)
    assert rust.shape == native.shape
    assert np.allclose(rust, native, rtol=1e-10, atol=1e-12, equal_nan=True)
    assert np.max(np.abs(rust - native)) < 1e-12


def test_forced_memmap_probabilities_match_in_memory(monkeypatch):
    model, _, topics, probabilities = build_model(monkeypatch=monkeypatch, threshold=1)
    assert isinstance(probabilities, np.memmap)
    assert probabilities.dtype == np.float32

    monkeypatch.delenv("BERTOPIC_PROBABILITY_MEMORY_LIMIT", raising=False)
    memory_model, _, memory_topics, memory_probabilities = build_model()
    assert np.array_equal(topics, memory_topics)
    assert np.allclose(
        np.asarray(probabilities, dtype=np.float64),
        np.asarray(memory_probabilities, dtype=np.float64),
        rtol=1e-6,
        atol=1e-7,
        equal_nan=True,
    )


def test_custom_tokenizer_uses_python_approximation_path():
    model, docs, _, _ = build_model()
    model.vectorizer_model = CountVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False)
    model.vectorizer_model.fit(docs)
    assert model._can_use_rust_approximate(False, " ", 4, 1)
    model.vectorizer_model = CountVectorizer(
        tokenizer=lambda text: list(text), token_pattern=None, lowercase=False
    )
    model.vectorizer_model.fit(docs)
    assert not model._can_use_rust_approximate(False, " ", 4, 1)


def test_approximate_distribution_rust_matches_python_path():
    model, docs, _, _ = build_model()
    assert model._can_use_rust_approximate(False, " ", 4, 1)
    cases = [
        dict(window=4, stride=1, min_similarity=0.0, padding=False, calculate_tokens=False),
        dict(window=4, stride=1, min_similarity=0.1, padding=True, calculate_tokens=False, batch_size=17),
        dict(window=4, stride=1, min_similarity=0.0, padding=False, calculate_tokens=True),
        dict(window=6, stride=3, min_similarity=0.2, padding=True, calculate_tokens=True, batch_size=13),
    ]
    original = model._can_use_rust_approximate
    for kwargs in cases:
        rust_dist, rust_tokens = model.approximate_distribution(docs, **kwargs)
        model._can_use_rust_approximate = lambda *args, **kw: False
        try:
            python_dist, python_tokens = model.approximate_distribution(docs, **kwargs)
        finally:
            model._can_use_rust_approximate = original
        assert np.allclose(rust_dist, python_dist, rtol=1e-10, atol=1e-12, equal_nan=True)
        if kwargs["calculate_tokens"]:
            assert len(rust_tokens) == len(python_tokens)
            for left, right in zip(rust_tokens, python_tokens):
                assert left.shape == right.shape
                assert np.allclose(left, right, rtol=1e-10, atol=1e-12, equal_nan=True)
        else:
            assert rust_tokens is None and python_tokens is None


def test_forced_streaming_approximate_distribution_matches_in_memory(monkeypatch):
    model, docs, _, _ = build_model()
    stream_docs = docs[:40] + ["", " ".join(docs[0].split()[:3])]
    cases = [
        dict(window=4, stride=1, min_similarity=0.0, padding=False, calculate_tokens=False),
        dict(window=4, stride=1, min_similarity=0.1, padding=True, calculate_tokens=False),
        dict(window=6, stride=2, min_similarity=0.05, padding=True, calculate_tokens=True),
        dict(window=4, stride=1, min_similarity=0.0, padding=False, calculate_tokens=True),
    ]
    for kwargs in cases:
        memory_dist, memory_tokens = model.approximate_distribution(
            stream_docs, batch_size=17, **kwargs
        )
        monkeypatch.setenv("BERTOPIC_APPROX_MEMORY_LIMIT", "1")
        monkeypatch.setenv("BERTOPIC_APPROX_CHUNK", "9")
        stream_dist, stream_tokens = model.approximate_distribution(
            stream_docs, batch_size=17, **kwargs
        )
        monkeypatch.delenv("BERTOPIC_APPROX_MEMORY_LIMIT", raising=False)
        monkeypatch.delenv("BERTOPIC_APPROX_CHUNK", raising=False)
        assert isinstance(stream_dist, np.memmap)
        assert stream_dist.dtype == np.float64
        assert np.array_equal(np.asarray(stream_dist), memory_dist)
        if kwargs["calculate_tokens"]:
            assert len(stream_tokens) == len(memory_tokens)
            for left, right in zip(stream_tokens, memory_tokens):
                assert left.shape == right.shape
                assert np.array_equal(np.asarray(left), right)
        else:
            assert stream_tokens is None and memory_tokens is None


def test_streaming_chunk_size_does_not_change_results(monkeypatch):
    model, docs, _, _ = build_model()
    monkeypatch.setenv("BERTOPIC_APPROX_MEMORY_LIMIT", "1")
    outputs = []
    for chunk in ("1", "7", "64"):
        monkeypatch.setenv("BERTOPIC_APPROX_CHUNK", str(chunk))
        dist, tokens = model.approximate_distribution(
            docs[:23], window=5, stride=2, min_similarity=0.05, padding=True, calculate_tokens=True
        )
        outputs.append((np.asarray(dist).copy(), [np.asarray(item).copy() for item in tokens]))
    for dist, tokens in outputs[1:]:
        assert np.array_equal(dist, outputs[0][0])
        assert len(tokens) == len(outputs[0][1])
        for left, right in zip(tokens, outputs[0][1]):
            assert np.array_equal(left, right)
    monkeypatch.delenv("BERTOPIC_APPROX_MEMORY_LIMIT", raising=False)
    monkeypatch.delenv("BERTOPIC_APPROX_CHUNK", raising=False)