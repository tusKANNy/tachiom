"""The unified Python API: tachiom.build / tachiom.load / tachiom.Index."""

import os
import tempfile

import numpy as np
import pytest

import tachiom

DIM = 64
TOKENS = 8


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


RNG = np.random.default_rng(0)
DOCS = unit(RNG.standard_normal((400, TOKENS, DIM))).astype(np.float32)
QUERIES = unit(RNG.standard_normal((10, 4, DIM))).astype(np.float32)
EXACT = np.einsum("qtd,nsd->qnts", QUERIES, DOCS).max(axis=3).sum(axis=2)
# Small data: global k-means, fixed seeds, and a search that probes every centroid.
BUILD = dict(total_centroids=64, kmeans_seed=1, pq_seed=1)
SEARCH = dict(k_centroids=64, k_docs_to_score=400, alpha=None)


@pytest.fixture(scope="module")
def index():
    return tachiom.build(list(DOCS), **BUILD)


def test_build_from_memory_and_search_batch(index):
    assert isinstance(index, tachiom.Index)
    assert len(index) == 400 and index.dim == DIM and index.n_tokens == 400 * TOKENS
    assert index.nbytes > 0
    dist, ids = index.search(list(QUERIES), k=10, **SEARCH)
    assert dist.shape == ids.shape == (10, 10)
    assert dist.dtype == np.float32 and ids.dtype == np.int64
    assert np.all(np.diff(dist, axis=1) <= 1e-6)
    # PQ scores approximate MaxSim: the true best document is among the top results.
    best = EXACT.argmax(axis=1)
    assert np.mean([b in row for b, row in zip(best, ids)]) >= 0.9


def test_query_forms_agree(index):
    batch = index.search(list(QUERIES), k=5, **SEARCH)
    single = index.search(QUERIES[0], k=5, **SEARCH)
    assert single[1].shape == (5,)
    np.testing.assert_array_equal(single[1], batch[1][0])
    pair = index.search((QUERIES.reshape(-1, DIM), np.full(10, 4)), k=5, **SEARCH)
    np.testing.assert_array_equal(pair[1], batch[1])
    stacked = index.search(QUERIES, k=5, **SEARCH)  # (n_queries, n_tokens, dim)
    np.testing.assert_array_equal(stacked[1], batch[1])


def test_variable_length_queries(index):
    queries = [QUERIES[0][:2], QUERIES[1], QUERIES[2][:3]]
    batch = index.search(queries, k=5, **SEARCH)
    for q, row in zip(queries, batch[1]):
        np.testing.assert_array_equal(index.search(q, k=5, **SEARCH)[1], row)


def test_missing_results_are_padded(index):
    dist, ids = index.search(QUERIES[0], k=450, **SEARCH)
    assert np.all(ids[400:] == -1) and np.all(np.isinf(dist[400:]))


def test_directory_builds_the_same_index(index):
    with tempfile.TemporaryDirectory() as tmp:
        np.save(os.path.join(tmp, "vectors.npy"), DOCS.reshape(-1, DIM).astype(np.float16))
        np.save(os.path.join(tmp, "doclens.npy"), np.full(400, TOKENS, dtype=np.int32))
        from_files = tachiom.build(tmp, **BUILD)
    np.testing.assert_array_equal(
        from_files.search(list(QUERIES), k=10, **SEARCH)[1], index.search(list(QUERIES), k=10, **SEARCH)[1]
    )


def test_precomputed_clustering(index):
    tokens = DOCS.reshape(-1, DIM)
    kmeans = tachiom.KMeans(n_centroids=64, seed=1)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "vectors.npy")
        np.save(path, tokens.astype(np.float16))
        kmeans.train(path)
    built = tachiom.build(list(DOCS), centroids=kmeans.centroids, assignments=kmeans.assignments, pq_seed=1)
    assert built.n_centroids == 64
    _, ids = built.search(list(QUERIES), k=10, **SEARCH)
    assert np.mean([b in row for b, row in zip(EXACT.argmax(axis=1), ids)]) >= 0.9
    with pytest.raises(ValueError, match="both centroids and assignments"):
        tachiom.build(list(DOCS), centroids=kmeans.centroids)


def test_token_ids_select_tac():
    token_ids = np.random.default_rng(1).integers(0, 50, 400 * TOKENS).astype(np.uint32)
    built = tachiom.build((DOCS.reshape(-1, DIM), np.full(400, TOKENS)), token_ids, pq_seed=1)
    assert len(built) == 400


def test_save_load(index):
    before = index.search(list(QUERIES), k=10, **SEARCH)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "t.index")
        index.save(path)
        loaded = tachiom.load(path)
    after = loaded.search(list(QUERIES), k=10, **SEARCH)
    np.testing.assert_array_equal(before[0], after[0])
    np.testing.assert_array_equal(before[1], after[1])


def test_input_errors():
    with pytest.raises(TypeError, match="multi-vector data"):
        tachiom.build(np.zeros((10, 4)))
    with pytest.raises(ValueError, match="not a directory"):
        tachiom.build("vectors.npy")
