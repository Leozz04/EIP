"""EIP (Empirical Interaction Propagation): difficulty-aware ranking via bidirectional score propagation."""

from .eip import (
    compute_stationary_distributions_bipartite,
    compute_stationary_distributions_bipartite_gpu,
    load_response_matrix,
    run,
)

__all__ = [
    "compute_stationary_distributions_bipartite",
    "compute_stationary_distributions_bipartite_gpu",
    "load_response_matrix",
    "run",
]
