"""Evaluate the selected configuration and baseline on 2026 records."""
import hashlib
import json
import argparse
from pathlib import Path

import pandas as pd
import stage3

old_path = Path('chicago_crashes.csv')
parser = argparse.ArgumentParser()
parser.add_argument('--test-path', default='chicago_crashes_2026.csv')
args = parser.parse_args()
test_path = Path(args.test_path)
train = stage3.load_data(old_path)
test = stage3.load_data(test_path)
combined = pd.concat([train, test], ignore_index=True)
winner = json.loads(Path('experiments/winner_20250420.json').read_text(encoding='utf-8'))
baseline = {'name': 'logistic_baseline', 'kind': 'logistic', 'features': 'base', 'params': {'C': 1.0}}
print('2026 range:', test.CRASH_DATE.min(), test.CRASH_DATE.max(), flush=True)
results = []
for spec in (baseline, winner):
    print('Evaluating:', spec['name'], flush=True)
    results.append(stage3.final_test(combined, spec, output=f'stage3_results/2026/{spec["name"]}'))
results_path = Path('experiments/evaluation_2026.csv')
pd.DataFrame(results).to_csv(results_path, index=False)
digest = hashlib.sha256()
with test_path.open('rb') as stream:
    for block in iter(lambda: stream.read(1024 * 1024), b''):
        digest.update(block)
metadata = {'source': 'https://data.cityofchicago.org/resource/85ca-t3if.csv',
            'sha256': digest.hexdigest(), 'rows_after_target_filter': len(test),
            'min_date': str(test.CRASH_DATE.min()), 'max_date': str(test.CRASH_DATE.max()),
            'training_snapshot_ends': str(train.CRASH_DATE.max())}
Path('experiments/evaluation_2026_metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
print(pd.DataFrame(results).to_string(index=False), flush=True)
