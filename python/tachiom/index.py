"""One entry point to the tachiom index, with the conventions shared by the tusKANNy libraries.

::

    import tachiom

    index = tachiom.build(data, token_ids)            # in memory, or a directory of .npy files
    distances, ids = index.search(queries, k=10, k_centroids=20)
    index.save("my.index")
    index = tachiom.load("my.index")

``data`` is one of:

* a list of ``(n_tokens, dim)`` arrays, one document each;
* a ``(tokens, lengths)`` pair: every token as one ``(N, dim)`` array, and the number of tokens
  of each document;
* a path to a directory holding ``vectors.npy`` (``(N, dim)`` float16), ``doclens.npy`` (tokens
  per document) and, optionally, ``token_ids.npy`` (the vocabulary id of each token).

``search`` takes one query, a ``(n_tokens, dim)`` array, or a batch of queries in the forms
above. It returns ``(distances, ids)`` NumPy arrays of shape ``(k,)`` for one query and
``(n_queries, k)`` for a batch. ``distances`` are MaxSim scores, best first. ``ids`` are the
positions of the documents in ``data``, padded with ``-1`` (and distance ``inf``) when fewer than
``k`` are found.

The class ``Tachiom`` remains available with its own API. ``Index.native`` is the ``Tachiom``
object that an ``Index`` wraps.
"""

from __future__ import annotations

import os
from typing import Optional, Tuple

import numpy as np

from ._tachiom import Tachiom

__all__ = ["Index", "build", "load"]

_FILES = ("vectors.npy", "doclens.npy", "token_ids.npy")
_U32_MAX = np.iinfo(np.uint32).max


def _tokens_and_lengths(data) -> Tuple[np.ndarray, np.ndarray]:
    """``(tokens (N, dim), lengths (n,))`` from a ``(tokens, lengths)`` pair or a list of documents."""
    if isinstance(data, tuple) and len(data) == 2 and np.ndim(data[0]) == 2 and np.ndim(data[1]) == 1:
        tokens, lengths = np.asarray(data[0]), np.asarray(data[1], dtype=np.int64)
        if lengths.sum() != tokens.shape[0]:
            raise ValueError(f"lengths sum to {lengths.sum()} but there are {tokens.shape[0]} tokens")
        return tokens, lengths
    if isinstance(data, np.ndarray) and data.ndim == 3:
        return data.reshape(-1, data.shape[2]), np.full(data.shape[0], data.shape[1], dtype=np.int64)
    try:
        docs = [np.asarray(d) for d in data]
    except TypeError:
        docs = []
    if not docs or any(d.ndim != 2 for d in docs):
        raise TypeError(
            "multi-vector data must be a list of (n_tokens, dim) arrays, a (tokens, lengths) pair, "
            "or a path to a directory of .npy files"
        )
    if len({d.shape[1] for d in docs}) != 1:
        raise ValueError("every token must have the same dimension")
    return np.concatenate(docs, axis=0), np.array([d.shape[0] for d in docs], dtype=np.int64)


def _as_f16_bits(tokens: np.ndarray) -> np.ndarray:
    """Tokens as the ``uint16`` bit patterns of float16 values, the storage layout of tachiom."""
    if tokens.dtype == np.uint16:
        return np.ascontiguousarray(tokens)
    return np.ascontiguousarray(tokens, dtype=np.float16).view(np.uint16)


def _array(value, dtype):
    if value is None:
        return None
    if isinstance(value, (str, os.PathLike)):
        value = np.load(os.fspath(value))
    return np.ascontiguousarray(value, dtype=dtype)


def build(
    data,
    token_ids=None,
    *,
    centroids=None,
    assignments=None,
    clustering: Optional[str] = None,
    **params,
) -> "Index":
    """Builds a tachiom index over ``data`` (see the module documentation for its forms).

    ``token_ids`` gives the vocabulary id of each token, as an array or a ``.npy`` path. For a
    directory, ``token_ids.npy`` is used when present. ``clustering`` defaults to ``"tac"``
    (token-aware clustering, which needs ``token_ids``) when token ids are available, and to
    ``"global"`` (k-means) otherwise.

    Given ``centroids`` (``(K, dim)``) and ``assignments`` (``(N,)``, the centroid of each token),
    the build skips the clustering step. They can come from ``tachiom.Tac``, ``tachiom.KMeans`` or
    any other clustering. Each is an array or a ``.npy`` path.

    ``params`` are the build parameters of ``tachiom.Tachiom.build`` (``total_centroids``,
    ``pq_sample_size``, ``hnsw_m``, ``ef_construction``, ``center_dataset``, ...).
    """
    if (centroids is None) != (assignments is None):
        raise ValueError("pass both centroids and assignments, or neither")
    precomputed = centroids is not None
    if precomputed and clustering is not None:
        raise ValueError("clustering cannot be set together with centroids and assignments")

    if isinstance(data, (str, os.PathLike)):
        directory = os.fspath(data)
        if not os.path.isdir(directory):
            raise ValueError(f"{directory!r} is not a directory holding vectors.npy and doclens.npy")
        vectors, doclens, default_ids = (os.path.join(directory, f) for f in _FILES)
        for path in (vectors, doclens):
            if not os.path.exists(path):
                raise ValueError(f"{directory!r} has no {os.path.basename(path)}")
        if token_ids is None and os.path.exists(default_ids):
            token_ids = default_ids
        if token_ids is not None and not isinstance(token_ids, (str, os.PathLike)):
            raise TypeError("when data is a directory, token_ids must be a .npy path")
        token_ids = None if token_ids is None else os.fspath(token_ids)
        if precomputed:
            if not all(isinstance(p, (str, os.PathLike)) for p in (centroids, assignments)):
                raise TypeError("when data is a directory, centroids and assignments must be .npy paths")
            native = Tachiom.build_from_centroids(
                vectors, token_ids, doclens, os.fspath(centroids), os.fspath(assignments), **params
            )
        else:
            clustering = clustering or ("tac" if token_ids is not None else "global")
            native = Tachiom.build(vectors, token_ids, doclens, clustering=clustering, **params)
        return Index(native)

    tokens, lengths = _tokens_and_lengths(data)
    tokens = _as_f16_bits(tokens)
    doclens = np.ascontiguousarray(lengths, dtype=np.int32)
    ids = _array(token_ids, np.uint32)
    if ids is not None and ids.shape != (tokens.shape[0],):
        raise ValueError(f"token_ids has shape {ids.shape}, but there are {tokens.shape[0]} tokens")
    if precomputed:
        native = Tachiom.build_from_centroids_arrays(
            tokens, ids, doclens, _array(centroids, np.float32), _array(assignments, np.uint32), **params
        )
    else:
        clustering = clustering or ("tac" if ids is not None else "global")
        native = Tachiom.build_from_arrays(tokens, ids, doclens, clustering=clustering, **params)
    return Index(native)


def load(path) -> "Index":
    """Reads an index written by :meth:`Index.save`."""
    return Index(Tachiom.load(os.fspath(path)))


class Index:
    """A tachiom index built by :func:`build` or read by :func:`load`."""

    def __init__(self, native: Tachiom):
        if not isinstance(native, Tachiom):
            raise TypeError(f"tachiom.Index wraps a tachiom.Tachiom, got {type(native).__name__}")
        self.native = native

    def __len__(self) -> int:
        return self.native.len

    @property
    def dim(self) -> int:
        """Dimension of the token vectors."""
        return self.native.dim

    @property
    def n_tokens(self) -> int:
        return self.native.n_tokens

    @property
    def n_centroids(self) -> int:
        return self.native.n_centroids

    @property
    def nbytes(self) -> int:
        """Bytes held by the index."""
        return self.native._space_usage_bytes

    def __repr__(self) -> str:
        return f"tachiom.Index(n={len(self)}, dim={self.dim}, n_centroids={self.n_centroids})"

    def document(self, i: int) -> np.ndarray:
        """The (decoded, approximate) token vectors of document ``i``."""
        return self.native.get_document_embeddings(int(i))

    def search(
        self,
        queries,
        k: int = 10,
        *,
        k_centroids: int = 20,
        k_docs_to_score: int = 500,
        ef_search: Optional[int] = None,
        alpha: Optional[float] = 0.45,
        beta: Optional[int] = None,
        lambda_: Optional[float] = None,
        num_threads: int = 0,
    ):
        """Returns ``(distances, ids)`` (see the module documentation).

        Gather: each query token retrieves its ``k_centroids`` nearest centroids with an HNSW
        search of beam width ``ef_search`` (by default ``1.5 * k_centroids``). ``lambda_`` stops
        this search early. Candidates scoring below ``alpha`` times the ``k``-th coarse score are
        dropped, and ``None`` keeps all of them. Refine: up to ``k_docs_to_score`` candidates are
        scored with PQ, and ``beta`` stops this step early.
        ``num_threads``: 0 uses every core, 1 runs serially, n uses n threads.
        """
        single = isinstance(queries, np.ndarray) and queries.ndim == 2
        tokens, lengths = _tokens_and_lengths([queries] if single else queries)
        offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.uint64)
        scores, ids = self.native.batch_search(
            np.ascontiguousarray(tokens, dtype=np.float32),
            int(lengths.size),
            int(k),
            offsets=offsets,
            num_threads=int(num_threads),
            k_centroids=int(k_centroids),
            k_docs_to_score=int(k_docs_to_score),
            ef_search=ef_search,
            alpha=alpha,
            beta=beta,
            lambda_=lambda_,
        )
        scores = np.asarray(scores, dtype=np.float32).reshape(-1, k)
        ids = np.asarray(ids).reshape(-1, k)
        missing = ids == _U32_MAX
        ids = ids.astype(np.int64)
        ids[missing] = -1
        scores[missing] = np.inf
        return (scores[0], ids[0]) if single else (scores, ids)

    def save(self, path) -> None:
        """Writes the index; :func:`load` reads it back."""
        self.native.save(os.fspath(path))
