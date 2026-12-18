import gzip, pickle, json
import numpy as np, pandas as pd

def _read(path):
    with gzip.open(path, 'rb') as f:
        raw = f.read()
    try:
        return pickle.loads(raw)
    except Exception:
        pass
    text = raw.decode('utf-8')
    try:
        return json.loads(text)
    except Exception:
        return [json.loads(l) for l in text.splitlines() if l.strip()]

def _records(obj, key):
    if isinstance(obj, pd.DataFrame):
        obj = obj.to_dict('records')
    if isinstance(obj, dict):
        return [(k, v) for k, v in obj.items()]
    return [(r.get(key, i), r) for i, r in enumerate(obj)]

def load_ratings(path, user_key='userId'):
    """-> DataFrame[user, item, rating, part] (part in train/test). Only ratings 0/1."""
    rows = []
    for u, r in _records(_read(path), user_key):
        for part, name in (('train', 'trainRatings'), ('test', 'testRatings')):
            for it, v in (r.get(name) or {}).items():
                if v in (0, 1):
                    rows.append((str(u), str(it), int(v), part))
    return pd.DataFrame(rows, columns=['user', 'item', 'rating', 'part'])

def load_meta(path, item_key='itemId', text_cols=None):
    recs = []
    for k, r in _records(_read(path), item_key):
        d = dict(r) if isinstance(r, dict) else {'value': r}
        d['item'] = str(d.get(item_key, k))
        recs.append(d)
    df = pd.DataFrame(recs)
    if text_cols is None:
        text_cols = [c for c in df.columns if c != 'item' and df[c].map(lambda x: isinstance(x, str)).mean() > 0.5
                     and df[c].astype(str).str.len().mean() > 15]
    df['text'] = df[text_cols].fillna('').astype(str).agg(' '.join, axis=1) if text_cols else ''
    return df, text_cols


def load_zen(data_dir, test_frac=0.2, reader=None):
    import pathlib
    reader = reader or pd.read_parquet
    root = pathlib.Path(data_dir)
    f = {n: next(root.rglob(n + '.parquet')) for n in ('user_items', 'item_names', 'item_sources')}
    ui = reader(f['user_items'])
    users, items, ords, parts = [], [], [], []
    for u, seq in zip(ui.user_id.values, ui.item_ids.values):
        s = list(dict.fromkeys(int(x) for x in seq))
        n_te = max(1, int(round(len(s) * test_frac))) if len(s) > 1 else 0
        cut = len(s) - n_te
        for k, it in enumerate(s):
            users.append(str(u)); items.append(str(it)); ords.append(k); parts.append('train' if k < cut else 'test')
    ratings = pd.DataFrame({'user': users, 'item': items, 'rating': 1, 'part': parts, 'ord': np.asarray(ords, float)})
    names = reader(f['item_names']).rename(columns={'id': 'item', 'name': 'text'})
    src = reader(f['item_sources']).rename(columns={'id': 'item'})
    meta = names.merge(src, on='item', how='left')
    meta['item'] = meta['item'].astype(str); meta['text'] = meta['text'].fillna('').astype(str)
    return ratings, meta, ['name']

def add_negatives(tr, te, catalog, ratio=1.0, seed=42):
    rng = np.random.RandomState(seed)
    cat = np.asarray(catalog, dtype=object)
    seen = pd.concat([tr[['user', 'item']], te[['user', 'item']]]).groupby('user').item.apply(set).to_dict()
    mx = tr.groupby('user')['ord'].max().to_dict()
    npos = tr.groupby('user').size().to_dict()
    us, its, ords = [], [], []
    for u, n in npos.items():
        k = max(1, int(round(n * ratio)))
        cand = cat[rng.randint(0, len(cat), size=min(k * 2 + 5, 10 * k + 20))]
        s = seen[u]; picked = []
        for c in cand:
            if c not in s:
                picked.append(c); s = s | {c} if False else s
            if len(picked) == k: break
        picked = list(dict.fromkeys(picked))
        us += [u] * len(picked); its += picked; ords += list(rng.uniform(0, mx[u] + 1, len(picked)))
    neg = pd.DataFrame({'user': us, 'item': its, 'rating': 0, 'part': 'train', 'ord': ords})
    return pd.concat([tr, neg], ignore_index=True)

def split_history(train, seed=42, hist_frac=0.6):
    rng = np.random.RandomState(seed)
    key = train['ord'].values if 'ord' in train.columns else rng.rand(len(train))
    t = train.assign(_k=key).sort_values(['user', '_k'], kind='stable')
    pos = t.groupby('user').cumcount()
    n = t.groupby('user')['item'].transform('size')
    t['part'] = np.where(pos < np.ceil(n * hist_frac), 'hist', 'future')
    return t.drop(columns='_k')
