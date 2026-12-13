"""Generate the stage 3 notebook from the maintained Python module."""
import json
import csv
from pathlib import Path

def md(text):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': text.splitlines(keepends=True)}

def code(text):
    return {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': text.splitlines(keepends=True)}

cells = [
    md('# Этап 3. Прогноз пострадавших в ДТП\n\nПродолжение `chicago_crashes_checkpoint1.ipynb`. Оценка вероятности наличия пострадавших после ДТП, когда уже известны тип столкновения и другие характеристики отчёта. Это не прогноз до ДТП. Основная метрика - AP, дополнительная - ROC-AUC. Обучение: 2018-2024, отбор на 2025, финальный тест: 2026.'),
    md('## Данные\n\nИсточник: [Chicago Data Portal](https://data.cityofchicago.org/Transportation/Traffic-Crashes-Crashes/85ca-t3if). Использованная выгрузка содержит данные до 20 апреля 2025 года.'),
    code('from pathlib import Path\nimport pandas as pd\nimport stage3\n\ndata_path = Path("chicago_crashes.csv")\nif not data_path.exists():\n    raise FileNotFoundError("Файл chicago_crashes.csv не найден")\ndf = stage3.load_data(data_path)\nprint("Период:", df.CRASH_DATE.min(), "-", df.CRASH_DATE.max())\ndf.groupby(df.CRASH_DATE.dt.year).target.agg(["size", "mean"])'),
    md('## Признаки и эксперименты\n\nBaseline повторяет признаки предыдущего этапа. Далее добавляются время, место и геопризнаки: расстояние до City Hall, категория названия улицы, ограничение скорости и расстояние до ближайшего ДТП из обучающей выборки с признаком перекрёстка. Последнее - приближение, не расстояние до реального перекрёстка; при обучении собственная точка исключается. Категории названия улиц также не являются официальной классификацией магистралей.\n\nТочки для пространственного индекса берутся только из обучения. Данные 2025 не участвуют в обучении преобразований; данные 2026 не участвуют в выборе модели.'),
    code('results, winner = stage3.experiments(df)\ndisplay(results.round(4))\nprint("Выбрана по AP:", winner)'),
    md('## Финальная проверка\n\nДля оценки на 2026 году модель обучается на данных за 2018-2025 годы. В использованной выгрузке данные за 2026 год отсутствуют.'),
    code('if (df.CRASH_DATE.dt.year == 2026).any():\n    test_result = stage3.final_test(df, winner)\n    display(pd.DataFrame([test_result]).round(4))\nelse:\n    print("Тест 2026 отсутствует в данном снимке; финальная проверка не выполнена.")'),
    md('## Выводы\n\nCatBoost с геопризнаками: AP 0,5293, ROC-AUC 0,8078. Логистическая регрессия baseline: AP 0,5177, ROC-AUC 0,7995. Удаление выбросов в исходном ноутбуке снизило AP.'),
]
snapshot = Path('experiments/validation_20250420.csv')
if snapshot.exists():
    with snapshot.open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    table = '| Вариант | AP | ROC-AUC |\n|---|---:|---:|\n' + '\n'.join(
        f"| {r['name']} | {float(r['AP']):.4f} | {float(r['ROC_AUC']):.4f} |" for r in rows)
    cells.insert(4, md('## Сохранённые результаты запуска\n\n'
        'Выгрузка до 20 апреля 2025 года: обучение - 767 000 строк, валидация - 30 061 строка. '
        'Этот снимок не содержит теста за 2026 год. Полный отчёт и настройки - в `stage3_report.md`.\n\n' + table))
    cells.insert(5, md('Дополнительное временное окно: обучение 2018-2022, отбор на 2023, переобучение на 2018-2023 и оценка на 2024. '
        'CatBoost с глубиной 6 и L2=10 получил на 2024 AP 0,5533 и ROC-AUC 0,8139; '
        'baseline - AP 0,5413 и ROC-AUC 0,8072. Это проверка устойчивости, а не полностью независимый тест: '
        'данные 2024 ранее участвовали в обучении при оценке на 2025.'))
for i, cell in enumerate(cells):
    cell['id'] = f'stage3-{i:02d}'
notebook = {'cells': cells, 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}, 'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 5}
Path('chicago_crashes_stage3.ipynb').write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding='utf-8')
