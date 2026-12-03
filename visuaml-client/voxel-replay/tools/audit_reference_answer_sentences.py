"""Recognize a few explicit factual sentence forms in recorded generations."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re


def explicit_first_sentence(text, country, answer):
    """Recognize only complete, predeclared forms; otherwise abstain."""
    city = re.escape(answer.strip())
    place = re.escape(country)
    forms = (rf'{city}', rf'{city} is the capital of {place}', rf'The capital of {place} is {city}')
    return bool(re.match(r'^\s*(?:' + '|'.join(forms) + r')\s*[.!?](?:\s|$)', text, re.IGNORECASE))


def run(path):
    receipt = json.loads(path.read_text(encoding='utf8'))
    rows = []
    for row in receipt['rows']:
        arms = {name: {'explicit_correct_first_sentence': explicit_first_sentence(
            arm['text'], row['country'], row['expected']), 'original_stop': arm['stop']}
                for name, arm in row['arms'].items()}
        rows.append({'country': row['country'], 'template_index': row['template_index'], 'arms': arms})
    return {'input_sha256': sha256(path.read_bytes()).hexdigest(),
            'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest(), 'rows': rows}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('input', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(run(args.input), indent=2) + '\n', encoding='utf8')
