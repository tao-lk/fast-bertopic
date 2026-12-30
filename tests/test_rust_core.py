import hdbscan
import numpy as np
import pytest
from hdbscan import HDBSCAN
from sklearn.feature_extraction.text import CountVectorizer
from umap import UMAP

from fast_bertopic import BERTopic
from fast_bertopic.cluster._rust_probability import all_points_membership_vectors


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
        calculate_probabilities=True,
        verbose=False,
    )
    embeddings = np.vstack(
        [rng.normal(loc=center * 3.0, scale=0.25, size=(22, 8)) for center in range(4)]
        + [rng.normal(0.0, 3.0, size=(2, 8))]
    )
    topics, probabilities = model.fit_transform(docs, embeddings=embeddings)
    return model, docs, topics, probabilities


def test_default_probabilities_match_upstream_default():
    assert BERTopic().calculate_probabilities is False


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


def test_rust_hdbscan_tree_matches_original_exactly():
    from sklearn.datasets import make_blobs

    from fast_bertopic.cluster import _rust_hdbscan as rust_hdbscan
    import hdbscan.hdbscan_ as hdbscan_module

    data, _ = make_blobs(
        n_samples=160,
        centers=4,
        n_features=5,
        random_state=3,
        cluster_std=0.8,
    )
    data = np.ascontiguousarray(data, dtype=np.float64)
    linkage, _ = hdbscan_module._hdbscan_boruvka_kdtree(
        data,
        min_samples=5,
        alpha=1.0,
        metric="euclidean",
        p=2,
        leaf_size=40,
        approx_min_span_tree=True,
        gen_min_span_tree=False,
        core_dist_n_jobs=4,
    )
    original = rust_hdbscan._original_tree_to_labels
    cases = [
        dict(min_cluster_size=5, cluster_selection_method="eom"),
        dict(
            min_cluster_size=5,
            cluster_selection_method="eom",
            allow_single_cluster=True,
        ),
        dict(min_cluster_size=5, cluster_selection_method="leaf"),
        dict(
            min_cluster_size=5,
            cluster_selection_method="eom",
            cluster_selection_epsilon=0.15,
        ),
        dict(
            min_cluster_size=5,
            cluster_selection_method="eom",
            match_reference_implementation=True,
        ),
        dict(min_cluster_size=5, cluster_selection_method="eom", max_cluster_size=30),
        dict(
            min_cluster_size=5,
            cluster_selection_method="eom",
            cluster_selection_epsilon_max=0.8,
        ),
    ]
    for settings in cases:
        expected = original(data, linkage, **settings)
        actual = rust_hdbscan._tree_to_labels(data, linkage, **settings)
        assert np.array_equal(expected[0], actual[0])
        assert np.array_equal(expected[1], actual[1])
        assert np.array_equal(expected[2], actual[2])
        for field in ["parent", "child", "lambda_val", "child_size"]:
            assert np.array_equal(expected[3][field], actual[3][field])
    condensed = rust_hdbscan._tree_to_labels(data, linkage, min_cluster_size=5)[3]
    assert np.array_equal(
        rust_hdbscan._original_outlier_scores(condensed),
        rust_hdbscan._outlier_scores(condensed),
    )


def test_rust_ctfidf_matches_python_path_exactly(monkeypatch):
    import scipy.sparse as sp

    import fast_bertopic.vectorizers._ctfidf as ctfidf_module
    from fast_bertopic.vectorizers import ClassTfidfTransformer

    rng = np.random.default_rng(23)
    n_rows, n_cols, nnz = 12, 140, 900
    rows = rng.integers(0, n_rows, size=nnz)
    cols = rng.integers(0, n_cols, size=nnz)
    values = rng.integers(1, 6, size=nnz).astype(np.int64)
    matrix = sp.csr_matrix((values, (rows, cols)), shape=(n_rows, n_cols))
    matrix.sum_duplicates()
    multiplier = rng.random(n_cols)
    for bm25 in [False, True]:
        for reduce in [False, True]:
            for use_multiplier in [False, True]:
                rust_model = ClassTfidfTransformer(
                    bm25_weighting=bm25,
                    reduce_frequent_words=reduce,
                )
                rust_model.fit(matrix, multiplier=multiplier if use_multiplier else None)
                rust_result = rust_model.transform(matrix.copy())
                with monkeypatch.context() as context:
                    context.setattr(ctfidf_module, "_core_module", lambda: None)
                    python_model = ClassTfidfTransformer(
                        bm25_weighting=bm25,
                        reduce_frequent_words=reduce,
                    )
                    python_model.fit(matrix, multiplier=multiplier if use_multiplier else None)
                    python_result = python_model.transform(matrix.copy())
                assert np.array_equal(rust_model._idf_diag.data, python_model._idf_diag.data)
                assert np.array_equal(rust_result.indptr, python_result.indptr)
                assert np.array_equal(rust_result.indices, python_result.indices)
                assert np.array_equal(rust_result.data, python_result.data)


def _umap_pairwise_entry():
    import umap.distances as distances
    import umap.umap_ as umap_module

    from fast_bertopic.dimensionality import _rust_umap

    if _rust_umap._original_numba_aware_pairwise_distances is not None:
        return (
            distances.numba_aware_pairwise_distances,
            _rust_umap._original_numba_aware_pairwise_distances,
        )
    return umap_module.pairwise_distances, _rust_umap._original_pairwise_distances


def test_rust_umap_cosine_matches_original_exactly():
    import umap.distances as distances

    entry, original = _umap_pairwise_entry()
    assert original is not None
    rng = np.random.default_rng(29)
    for dtype in [np.float32, np.float64]:
        for shape in [(1, 7), (5, 16), (23, 64)]:
            matrix = rng.normal(size=shape).astype(dtype)
            matrix[0] = 0.0
            if shape[0] > 2:
                matrix[1] = matrix[2]
            wide = rng.normal(size=(shape[0], shape[1] * 2)).astype(dtype)
            non_contiguous = wide[:, ::2]
            for data in [matrix, non_contiguous]:
                expected = original(data, metric=distances.cosine)
                actual = entry(data, metric=distances.cosine)
                assert actual.dtype == expected.dtype
                assert np.array_equal(expected, actual)


def test_rust_umap_installs_available_upstream_entry():
    import umap.distances as distances
    import umap.umap_ as umap_module

    from fast_bertopic.dimensionality import _rust_umap

    if hasattr(umap_module, "pairwise_distances"):
        assert "legacy" in _rust_umap._patched_api
        assert _rust_umap._original_pairwise_distances is not None
        assert getattr(umap_module, "_bertopic_rust_umap_installed", False)
    if hasattr(distances, "numba_aware_pairwise_distances"):
        assert "numba_aware" in _rust_umap._patched_api
        assert _rust_umap._original_numba_aware_pairwise_distances is not None
        assert getattr(distances, "_bertopic_rust_umap_installed", False)


def test_rust_umap_wrappers_support_both_upstream_entry_points(monkeypatch):
    import umap.distances as distances

    from fast_bertopic import _core
    from fast_bertopic.dimensionality import _rust_umap

    monkeypatch.delenv("BERTOPIC_UMAP_MEMORY_LIMIT", raising=False)
    monkeypatch.delenv("BERTOPIC_UMAP_CHUNK_BYTES", raising=False)
    rng = np.random.default_rng(41)
    matrix = rng.normal(size=(9, 24)).astype(np.float32)
    expected = _core.umap_pairwise_cosine_f32(matrix)
    calls = []

    def original(*args, **kwargs):
        calls.append((args, kwargs))
        return "fallback"

    legacy = _rust_umap._make_legacy_wrapper(original, _core, distances.cosine, True)
    numba_aware = _rust_umap._make_numba_aware_wrapper(
        original, _core, distances.cosine, True
    )
    assert np.array_equal(legacy(matrix, metric=distances.cosine), expected)
    assert np.array_equal(numba_aware(matrix, metric=distances.cosine), expected)
    assert np.array_equal(numba_aware(matrix, distances.cosine), expected)
    assert legacy(matrix, np.ones_like(matrix), metric=distances.cosine) == "fallback"
    assert numba_aware(matrix, distances.cosine, Y=np.ones_like(matrix)) == "fallback"
    assert len(calls) == 2


def test_umap_chunked_cosine_matches_in_memory_and_chunk_invariance(monkeypatch):
    import umap.distances as distances

    from fast_bertopic import _core
    from fast_bertopic.dimensionality import _rust_umap

    entry, _ = _umap_pairwise_entry()
    rng = np.random.default_rng(31)
    for dtype, full_kernel, row_kernel in [
        (np.float32, _core.umap_pairwise_cosine_f32, _core.umap_pairwise_cosine_rows_f32),
        (np.float64, _core.umap_pairwise_cosine_f64, _core.umap_pairwise_cosine_rows_f64),
    ]:
        matrix = rng.normal(size=(137, 24)).astype(dtype)
        expected = full_kernel(matrix)
        rows = np.vstack([row_kernel(matrix, start, min(137, start + 13)) for start in range(0, 137, 13)])
        assert np.array_equal(rows, expected)
        invalid_ranges = [(5, 4), (0, 138)]
        for row_start, row_end in invalid_ranges:
            with pytest.raises(ValueError):
                row_kernel(matrix, row_start, row_end)
        if dtype == np.float32 and not getattr(_rust_umap, "_float32_fast_path", True):
            # 旧版 UMAP 的 float32 余弦距离返回 float64，回退上游路径以保持结果完全一致
            continue
        monkeypatch.delenv("BERTOPIC_UMAP_MEMORY_LIMIT", raising=False)
        monkeypatch.delenv("BERTOPIC_UMAP_CHUNK_BYTES", raising=False)
        normal = entry(matrix, metric=distances.cosine)
        assert type(normal) is np.ndarray
        assert np.array_equal(normal, expected)
        monkeypatch.setenv("BERTOPIC_UMAP_MEMORY_LIMIT", "1")
        for chunk in ["1024", "4096", None]:
            if chunk is None:
                monkeypatch.delenv("BERTOPIC_UMAP_CHUNK_BYTES", raising=False)
            else:
                monkeypatch.setenv("BERTOPIC_UMAP_CHUNK_BYTES", chunk)
            streamed = entry(matrix, metric=distances.cosine)
            assert isinstance(streamed, np.memmap)
            assert streamed.dtype == dtype
            assert streamed.shape == expected.shape
            assert np.array_equal(np.asarray(streamed), expected)
    monkeypatch.delenv("BERTOPIC_UMAP_MEMORY_LIMIT", raising=False)
    monkeypatch.delenv("BERTOPIC_UMAP_CHUNK_BYTES", raising=False)


def test_umap_memory_limit_uses_half_of_available_memory(monkeypatch):
    from fast_bertopic.dimensionality import _rust_umap

    monkeypatch.delenv("BERTOPIC_UMAP_MEMORY_LIMIT", raising=False)
    monkeypatch.setattr(
        _rust_umap,
        "_available_memory_bytes",
        lambda: 8 * 1024 * 1024 * 1024,
    )
    assert _rust_umap.umap_memory_limit_bytes() == 4 * 1024 * 1024 * 1024
    monkeypatch.setattr(
        _rust_umap,
        "_available_memory_bytes",
        lambda: 100 * 1024 * 1024,
    )
    assert _rust_umap.umap_memory_limit_bytes() == 64 * 1024 * 1024


def test_umap_fit_chunked_distances_matches_in_memory(monkeypatch):
    rng = np.random.default_rng(37)
    matrix = rng.normal(size=(120, 8)).astype(np.float32)
    monkeypatch.delenv("BERTOPIC_UMAP_MEMORY_LIMIT", raising=False)
    monkeypatch.delenv("BERTOPIC_UMAP_CHUNK_BYTES", raising=False)
    baseline = UMAP(
        n_components=4,
        n_neighbors=8,
        min_dist=0.0,
        random_state=42,
    ).fit_transform(matrix)
    monkeypatch.setenv("BERTOPIC_UMAP_MEMORY_LIMIT", "1")
    monkeypatch.setenv("BERTOPIC_UMAP_CHUNK_BYTES", "1024")
    chunked = UMAP(
        n_components=4,
        n_neighbors=8,
        min_dist=0.0,
        random_state=42,
    ).fit_transform(matrix)
    assert np.array_equal(baseline, chunked)