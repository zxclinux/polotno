class PopularityMismatchError(Exception):
    """popularity.npz was built for another catalog than embeddings.npz."""


class ClustersMismatchError(Exception):
    """clusters.npz was built for another catalog than embeddings.npz."""
