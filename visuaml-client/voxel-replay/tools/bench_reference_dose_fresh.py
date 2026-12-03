"""Run the frozen dose-selection protocol on new countries and prompts."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import bench_reference_dose as experiment


experiment.COUNTRIES = ('Portugal', 'Ireland', 'Sweden', 'Norway', 'Poland', 'Finland', 'Spain', 'Russia')
experiment.CAPITALS = {'Poland': ' Warsaw', 'Finland': ' Helsinki', 'Spain': ' Madrid', 'Russia': ' Moscow'}
experiment.TEMPLATES = (
    'The capital of {} is',
    'In a geography book, the capital of {} is',
    'This question concerns geography. The capital of {} is',
    'For the record, the capital of {} is',
)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    receipt = experiment.run(args.checkpoint)
    receipt['fresh_protocol_sha256'] = sha256(Path(__file__).read_bytes()).hexdigest()
    args.output.write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf8')
