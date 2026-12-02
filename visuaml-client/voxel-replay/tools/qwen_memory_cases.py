"""Frozen discovery and transfer prompts for the Qwen and Bonsai memory probes."""

CAPITALS = [
    ("France", "Italy", " Paris", " Rome"),
    ("Japan", "China", " Tokyo", " Beijing"),
    ("Russia", "Spain", " Moscow", " Madrid"),
    ("Sweden", "Norway", " Stockholm", " Oslo"),
    ("Germany", "Austria", " Berlin", " Vienna"),
    ("Greece", "Egypt", " Athens", " Cairo"),
    ("Portugal", "Ireland", " Lisbon", " Dublin"),
    ("Mexico", "Canada", " Mexico", " Ottawa"),
]


# Discovery pairs supply head rankings. The transfer pairs do not inform them.
DISCOVERY = CAPITALS[:4]
TRANSFER = CAPITALS[4:] + [
    ("Poland", "Finland", " Warsaw", " Helsinki"),
    ("Hungary", "Romania", " Budapest", " Bucharest"),
    ("Turkey", "Belgium", " Ankara", " Brussels"),
    ("Argentina", "Brazil", " Buenos", " Brasilia"),
]
CODES = ("red moon", "blue star", "green door", "black bird")
FACT_SUFFIX = " The capital city is"
RECALL_SUFFIX = "\nNotebook code:"


def directional(pairs):
    for i, (source, target, old, new) in enumerate(pairs):
        for a, b, x, y in ((source, target, old, new), (target, source, new, old)):
            yield a, b, x, y, CODES[i % len(CODES)]


def prefix(country, code):
    return f"Notebook code: {code}.\nThe country is {country}."

def other_code(code):
    return CODES[(CODES.index(code) + 1) % len(CODES)]
