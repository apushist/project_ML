"""Temporal model selection for Chicago crash injury prediction."""
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.neighbors import NearestNeighbors

SEED = 42
BASE_NUM = ['POSTED_SPEED_LIMIT', 'NUM_UNITS']
BASE_CAT = ['FIRST_CRASH_TYPE', 'WEATHER_CONDITION', 'LIGHTING_CONDITION',
            'TRAFFICWAY_TYPE', 'ROADWAY_SURFACE_COND', 'TRAFFIC_CONTROL_DEVICE',
            'ALIGNMENT', 'ROAD_DEFECT', 'DEVICE_CONDITION',
            'INTERSECTION_RELATED_I', 'CRASH_HOUR', 'CRASH_MONTH', 'IS_WEEKEND']
LOCATION = ['BEAT_OF_OCCURRENCE', 'LATITUDE', 'LONGITUDE', 'STREET_NAME']
TIME = ['DAY_OF_WEEK', 'HOUR_SIN', 'HOUR_COS', 'MONTH_SIN', 'MONTH_COS']


def load_data(path):
    required = set(BASE_NUM + [c for c in BASE_CAT if c != 'IS_WEEKEND'] + LOCATION + ['CRASH_DATE', 'INJURIES_TOTAL'])
    df = pd.read_csv(path, usecols=lambda col: col in required, low_memory=False)
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f'Missing columns: {sorted(missing)}')
    raw_date = df['CRASH_DATE']
    parsed = pd.to_datetime(raw_date, format='%m/%d/%Y %I:%M:%S %p', errors='coerce')
    other = parsed.isna() & raw_date.notna()
    if other.any():
        parsed.loc[other] = pd.to_datetime(raw_date[other], format='mixed', errors='coerce')
    df['CRASH_DATE'] = parsed
    df['INJURIES_TOTAL'] = pd.to_numeric(df['INJURIES_TOTAL'], errors='coerce')
    print('Removed missing target:', df['INJURIES_TOTAL'].isna().sum(),
          '; invalid dates:', df['CRASH_DATE'].isna().sum())
    df = df.dropna(subset=['INJURIES_TOTAL', 'CRASH_DATE']).copy()
    df['target'] = (df['INJURIES_TOTAL'] > 0).astype(int)
    return df


def features(df, variant='base', reference=None, is_training=False):
    x = df[BASE_NUM + [c for c in BASE_CAT if c != 'IS_WEEKEND']].copy()
    x['IS_WEEKEND'] = (df['CRASH_DATE'].dt.dayofweek >= 5).astype(str)
    nums, cats = BASE_NUM.copy(), BASE_CAT.copy()
    if variant in ('time', 'time_location') or variant.startswith('geo'):
        x['DAY_OF_WEEK'] = df['CRASH_DATE'].dt.dayofweek.astype(str)
        for col, period, prefix in [('CRASH_HOUR', 24, 'HOUR'), ('CRASH_MONTH', 12, 'MONTH')]:
            value = pd.to_numeric(df[col], errors='coerce')
            x[prefix + '_SIN'] = np.sin(2 * np.pi * value / period)
            x[prefix + '_COS'] = np.cos(2 * np.pi * value / period)
        cats += ['DAY_OF_WEEK']
        nums += TIME[1:]
    if variant in ('location', 'time_location') or variant.startswith('geo'):
        x['BEAT_OF_OCCURRENCE'] = pd.to_numeric(df['BEAT_OF_OCCURRENCE'], errors='coerce').astype('Int64').astype('string')
        x['LATITUDE'] = pd.to_numeric(df['LATITUDE'], errors='coerce').where(lambda s: s.between(41, 43))
        x['LONGITUDE'] = pd.to_numeric(df['LONGITUDE'], errors='coerce').where(lambda s: s.between(-89, -87))
        cats += ['BEAT_OF_OCCURRENCE']
        nums += ['LATITUDE', 'LONGITUDE']
    if variant.startswith('geo'):
        # Great-circle distances, in km. Chicago City Hall is the fixed centre.
        lat, lon = x['LATITUDE'], x['LONGITUDE']
        rlat, rlon = np.radians(lat), np.radians(lon)
        dlat, dlon = rlat - np.radians(41.8837), rlon - np.radians(-87.6324)
        a = np.sin(dlat / 2)**2 + np.cos(rlat) * np.cos(np.radians(41.8837)) * np.sin(dlon / 2)**2
        x['DIST_CENTER_KM'] = 6371 * 2 * np.arcsin(np.sqrt(a.clip(0, 1)))
        # A street-name suffix is a proxy, not a road hierarchy classification.
        name = df['STREET_NAME'].astype('string').fillna('').str.upper()
        x['ROAD_NAME_TYPE'] = np.select(
            [name.str.contains(r'EXPY|EXPRESSWAY|INTERSTATE|\bHWY\b', regex=True, na=False).to_numpy(dtype=bool),
             name.str.contains(r'\b(?:BLVD|BOULEVARD|DR|DRIVE)\b', regex=True, na=False).to_numpy(dtype=bool),
             name.str.contains(r'\b(?:AVE|AVENUE)\b', regex=True, na=False).to_numpy(dtype=bool)],
            ['HIGHWAY', 'BOULEVARD_DRIVE', 'AVENUE'], default='OTHER')
        x['HIGH_SPEED_LIMIT'] = (x['POSTED_SPEED_LIMIT'] >= 35).astype(str)
        cats += ['ROAD_NAME_TYPE', 'HIGH_SPEED_LIMIT']
        nums += ['DIST_CENTER_KM', 'DIST_INTERSECTION_PROXY_KM']
        if reference is None:
            raise ValueError('geo features require training reference')
        ref_lat = pd.to_numeric(reference['LATITUDE'], errors='coerce')
        ref_lon = pd.to_numeric(reference['LONGITUDE'], errors='coerce')
        mask = reference['INTERSECTION_RELATED_I'].eq('Y') & ref_lat.between(41, 43) & ref_lon.between(-89, -87)
        points = np.radians(np.column_stack([ref_lat[mask], ref_lon[mask]]))
        valid = lat.notna() & lon.notna()
        dist = np.full(len(x), np.nan)
        if variant in ('geo', 'geo_intersection') and len(points) >= 2 and valid.any():
            nn = NearestNeighbors(n_neighbors=2 if is_training else 1, algorithm='ball_tree', metric='haversine').fit(points)
            distances, _ = nn.kneighbors(np.radians(np.column_stack([lat[valid], lon[valid]])))
            # Only rows included as landmarks need their own point excluded.
            selected = distances[:, 0].copy()
            if is_training:
                is_landmark = df.loc[valid, 'INTERSECTION_RELATED_I'].eq('Y').to_numpy()
                selected[is_landmark] = distances[is_landmark, 1]
            dist[np.asarray(valid)] = selected * 6371
        x['DIST_INTERSECTION_PROXY_KM'] = dist
        if variant != 'geo':
            keep = {'geo_center': ['DIST_CENTER_KM'],
                    'geo_intersection': ['DIST_INTERSECTION_PROXY_KM'],
                    'geo_roads': ['ROAD_NAME_TYPE', 'HIGH_SPEED_LIMIT']}[variant]
            nums = [c for c in nums if c not in ('DIST_CENTER_KM', 'DIST_INTERSECTION_PROXY_KM') or c in keep]
            cats = [c for c in cats if c not in ('ROAD_NAME_TYPE', 'HIGH_SPEED_LIMIT') or c in keep]
            x = x.drop(columns=[c for c in ['DIST_CENTER_KM', 'DIST_INTERSECTION_PROXY_KM', 'ROAD_NAME_TYPE', 'HIGH_SPEED_LIMIT'] if c not in keep])
    for c in nums:
        x[c] = pd.to_numeric(x[c], errors='coerce').astype(float)
    for c in cats:
        x[c] = x[c].astype('string').fillna('MISSING').astype(str)
    return x, nums, cats


def build(kind, nums, cats, params):
    if kind == 'catboost':
        return CatBoostClassifier(loss_function='Logloss', random_seed=SEED, verbose=False,
                                  allow_writing_files=False, thread_count=4, **params)
    prep = ColumnTransformer([
        ('num', Pipeline([('impute', SimpleImputer(strategy='median', keep_empty_features=True)),
                          ('scale', StandardScaler())]), nums),
        ('cat', OneHotEncoder(handle_unknown='ignore'), cats),
    ])
    model = (LogisticRegression(max_iter=500, **params) if kind == 'logistic' else
             RandomForestClassifier(random_state=SEED, n_jobs=-1, **params))
    return Pipeline([('preprocess', prep), ('model', model)])


def fit_predict(train, valid, spec):
    variant, kind, params = spec['features'], spec['kind'], spec['params']
    x, nums, cats = features(train, variant, reference=train, is_training=True)
    v, _, _ = features(valid, variant, reference=train)
    model = build(kind, nums, cats, params)
    started = time.monotonic()
    if kind == 'catboost':
        # CatBoost requires finite numerical values and string categorical values.
        model.fit(x, train.target, cat_features=cats)
    else:
        model.fit(x, train.target)
    prob = model.predict_proba(v)[:, 1]
    return model, prob, time.monotonic() - started


def metrics(y, prob):
    return {'AP': average_precision_score(y, prob), 'ROC_AUC': roc_auc_score(y, prob)}


def experiments(df, output='stage3_results', resume=False, train_end=2024, validation_year=2025):
    out = Path(output)
    out.mkdir(exist_ok=True, parents=True)
    years = df.CRASH_DATE.dt.year
    if validation_year <= train_end:
        raise ValueError('Validation must be later than training')
    train = df.loc[years.between(2018, train_end)].copy()
    val = df.loc[years == validation_year].copy()
    if train.empty or val.empty or (train.target.nunique() < 2) or (val.target.nunique() < 2):
        raise ValueError('Need both classes in training and validation')
    print('Train:', len(train), 'validation:', len(val), 'positive:', val.target.mean())
    specs = [
        {'name': 'logistic_baseline', 'kind': 'logistic', 'features': 'base', 'params': {'C': 1.0}},
        {'name': 'logistic_time', 'kind': 'logistic', 'features': 'time', 'params': {'C': 1.0}},
        {'name': 'logistic_location', 'kind': 'logistic', 'features': 'location', 'params': {'C': 1.0}},
        {'name': 'logistic_time_location', 'kind': 'logistic', 'features': 'time_location', 'params': {'C': 1.0}},
        {'name': 'logistic_geo', 'kind': 'logistic', 'features': 'geo', 'params': {'C': 1.0}},
        {'name': 'logistic_geo_center', 'kind': 'logistic', 'features': 'geo_center', 'params': {'C': 1.0}},
        {'name': 'logistic_geo_intersection', 'kind': 'logistic', 'features': 'geo_intersection', 'params': {'C': 1.0}},
        {'name': 'logistic_geo_roads', 'kind': 'logistic', 'features': 'geo_roads', 'params': {'C': 1.0}},
        {'name': 'random_forest', 'kind': 'forest', 'features': 'base', 'params': {'n_estimators': 100, 'max_depth': 14, 'min_samples_leaf': 30, 'max_features': 'sqrt'}},
    ]
    for depth, l2 in [(4, 3), (6, 3), (6, 10)]:
        specs.append({'name': f'catboost_d{depth}_l2{l2}', 'kind': 'catboost', 'features': 'time_location',
                      'params': {'iterations': 120, 'depth': depth, 'learning_rate': 0.05, 'l2_leaf_reg': l2}})
    specs.append({'name': 'catboost_geo', 'kind': 'catboost', 'features': 'geo',
                  'params': {'iterations': 120, 'depth': 6, 'learning_rate': 0.05, 'l2_leaf_reg': 3}})
    dummy = DummyClassifier(strategy='prior').fit(np.zeros((len(train), 1)), train.target)
    rows = [{'name': 'dummy', 'features': '-', 'params': '{}', 'seconds': 0,
             **metrics(val.target, dummy.predict_proba(np.zeros((len(val), 1)))[:, 1])}]
    # Resume is opt-in and only safe with the same input snapshot and configuration.
    if resume and (out / 'validation.csv').exists():
        rows = pd.read_csv(out / 'validation.csv').drop(columns=['delta_AP'], errors='ignore').to_dict('records')
    for spec in specs:
        if any(row['name'] == spec['name'] and row['params'] == json.dumps(spec['params']) for row in rows):
            print('Reusing', spec['name'], flush=True)
            continue
        rows = [row for row in rows if row['name'] != spec['name']]
        print('Training', spec['name'], flush=True)
        _, prob, seconds = fit_predict(train, val, spec)
        rows.append({'name': spec['name'], 'features': spec['features'],
                     'params': json.dumps(spec['params']), 'seconds': seconds, **metrics(val.target, prob)})
        pd.DataFrame(rows).to_csv(out / 'validation.csv', index=False)
    results = pd.DataFrame(rows).sort_values('AP', ascending=False)
    results['delta_AP'] = results.AP - results.loc[results.name == 'logistic_baseline', 'AP'].iloc[0]
    results.to_csv(out / 'validation.csv', index=False)
    winner_name = results.loc[results.name != 'dummy'].iloc[0]['name']
    winner = next(s for s in specs if s['name'] == winner_name)
    (out / 'winner.json').write_text(json.dumps(winner, indent=2), encoding='utf-8')
    print(results.to_string(index=False))
    return results, winner


def final_test(df, winner, output='stage3_results', train_end=2025, test_year=2026):
    years = df.CRASH_DATE.dt.year
    if test_year <= train_end:
        raise ValueError('Test must be later than training')
    train = df.loc[years.between(2018, train_end)].copy()
    test = df.loc[years == test_year].copy()
    if test.empty or test.target.nunique() < 2:
        raise ValueError('Test must contain both classes')
    _, prob, seconds = fit_predict(train, test, winner)
    result = {'name': winner['name'], 'train_rows': len(train), 'test_rows': len(test),
              'test_positive_rate': test.target.mean(), 'seconds': seconds, **metrics(test.target, prob)}
    Path(output).mkdir(exist_ok=True, parents=True)
    Path(output, 'test.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    return result
