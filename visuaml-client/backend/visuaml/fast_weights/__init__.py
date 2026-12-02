
"""Reference algebra and bounded state edits for recurrent tensor memories."""
from .algebra import Edit, contributions, effective_queries, multi_query_edit, protected_edit, transition, update
from .constraints import address_basis, bounded_step, constrained_edit

__all__ = [
    "Edit",
    "address_basis",
    "bounded_step",
    "constrained_edit",
    "contributions",
    "effective_queries",
    "multi_query_edit",
    "protected_edit",
    "transition",
    "update",
]
