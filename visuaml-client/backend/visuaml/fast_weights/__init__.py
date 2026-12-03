
"""Reference algebra and bounded state edits for recurrent tensor memories."""
from .algebra import Edit, contributions, effective_queries, multi_query_edit, protected_edit, transition, update
from .constraints import address_basis, bounded_step, constrained_edit, linear_guard_limit, response_weighted_step

__all__ = [
    "Edit",
    "address_basis",
    "bounded_step",
    "constrained_edit",
    "contributions",
    "effective_queries",
    "linear_guard_limit",
    "multi_query_edit",
    "protected_edit",
    "response_weighted_step",
    "transition",
    "update",
]
