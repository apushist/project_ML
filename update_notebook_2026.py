"""Append the saved 2026 evaluation to the executed notebook."""
import nbformat
import json
import pandas as pd
from nbclient import NotebookClient

path = 'chicago_crashes_stage3.ipynb'
notebook = nbformat.read(path, as_version=4)
metadata = json.loads(open('experiments/evaluation_2026_metadata.json', encoding='utf-8').read())
results = pd.read_csv('experiments/evaluation_2026.csv')
baseline = results.iloc[0]
notebook.cells = [c for c in notebook.cells if c.get('id') not in ('stage3-2026-description', 'stage3-2026-results')]
notebook.cells.append(nbformat.v4.new_markdown_cell(
    '## Проверка на 2026 году\n\n'
    f'Обучение: 2018 год - 20 апреля 2025 года, {int(baseline.train_rows):,} записей. '
    f'Тест: {metadata["min_date"]} - {metadata["max_date"]}, {int(baseline.test_rows):,} записей. '
    f'Доля положительного класса в тесте - {baseline.test_positive_rate:.2%}. '
    'Данные охватывают неполный 2026 год.', id='stage3-2026-description'))
notebook.cells.append(nbformat.v4.new_code_cell(
    'import pandas as pd\n'
    'results_2026 = pd.read_csv("experiments/evaluation_2026.csv")\n'
    'results_2026[["name", "train_rows", "test_rows", "AP", "ROC_AUC"]].round(4)',
    id='stage3-2026-results'))
client = NotebookClient(notebook, timeout=120, resources={'metadata': {'path': '.'}})
with client.setup_kernel():
    client.execute_cell(notebook.cells[-1], len(notebook.cells) - 1, execution_count=4)
nbformat.write(notebook, path)
