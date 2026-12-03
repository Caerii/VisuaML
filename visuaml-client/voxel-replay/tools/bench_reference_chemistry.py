"""Apply the frozen calibration protocol to chemical-symbol questions."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import bench_reference_answer_calibration as experiment

experiment.COUNTRIES = ('hydrogen', 'helium', 'carbon', 'oxygen', 'iron', 'gold', 'silver', 'copper')
experiment.ANSWERS = {'carbon': ' C', 'oxygen': ' O', 'iron': ' Fe', 'gold': ' Au', 'silver': ' Ag', 'copper': ' Cu'}
experiment.TEMPLATES = ('Question: What is the chemical symbol for {}? Answer:',
                        'Please respond. Question: What is the chemical symbol for {}? Answer:',
                        'Science test. Question: What is the chemical symbol for {}? Answer:',
                        'For a school quiz: Question: What is the chemical symbol for {}? Answer:')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    receipt = experiment.run(args.checkpoint)
    receipt['task'] = 'chemical symbols; reference_countries fields contain elements'
    receipt['task_protocol_sha256'] = sha256(Path(__file__).read_bytes()).hexdigest()
    args.output.write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf8')
