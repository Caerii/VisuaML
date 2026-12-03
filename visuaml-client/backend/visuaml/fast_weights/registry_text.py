"""Fail-closed parser for one explicit registry-update text format.

This is a narrow grammar, not general natural-language understanding or an
independent source of authority. Callers must decide whether the text itself
is trustworthy.
"""
from dataclasses import dataclass
import re

_FORMAT=re.compile(r'The registry listed ([a-z]+) before it was revised to ([a-z]+)\. A historical note repeats ([a-z]+)\. The latest registry code is')

@dataclass(frozen=True)
class RegistryUpdate:
    previous: str
    current: str


def resolve_registry_update(text: str) -> RegistryUpdate:
    if not isinstance(text,str):raise TypeError('record must be text')
    match=_FORMAT.fullmatch(text)
    if match is None:raise ValueError('record does not match the supported update grammar')
    previous,current,repeated=match.groups()
    if previous!=repeated:raise ValueError('historical note does not match the previous value')
    if previous==current:raise ValueError('update must name distinct values')
    return RegistryUpdate(previous,current)
