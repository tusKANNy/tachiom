"""tachiom: an IVF-PQ index for multi-vector (late interaction) retrieval.

``tachiom.build`` builds an index from in-memory data or from a directory of ``.npy`` files.
``tachiom.load`` reads a saved index back, and ``Index.search`` searches it (see
``tachiom.index``). The classes ``Tachiom``, ``Tac`` and ``KMeans`` remain available.
"""

from ._tachiom import KMeans, Tac, Tachiom, auto_build_params
from .index import Index, build, load

__all__ = ["Index", "build", "load", "Tachiom", "Tac", "KMeans", "auto_build_params"]
