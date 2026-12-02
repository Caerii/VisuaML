
"""Compatibility imports for the existing fast-weight research runners."""
import _visuaml_source  # noqa: F401
from visuaml.fast_weights.algebra import (
    Edit, contributions, effective_queries, multi_query_edit, protected_edit, transition, update,
)

__all__ = ["Edit", "contributions", "effective_queries", "multi_query_edit", "protected_edit", "transition", "update"]
