import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

ATTR_FEATS = ['als_cos', 'emb_cos', 'tfidf_cos', 'rank_als', 'rank_content', 'cooc', 'jaccard',
              'pop_a', 'pop_c', 'rate_c', 'neg_c', 'rel']

def build_examples(future, hist_pos, pairs, iidx, uidx, max_anchors=5, seed=42, seen=None, n_hard=0):
    rng = np.random.RandomState(seed)
    key = dict(zip(zip(pairs.a.values.tolist(), pairs.c.values.tolist()), range(len(pairs))))
    rows = []
    by_a = pairs.groupby('a').indices if n_hard else None
    hp = hist_pos.groupby('user')['ai'].apply(list)
    for u, g in future.groupby('user'):
        if u not in hp.index: continue
        anchors = hp[u]
        if len(anchors) > max_anchors: anchors = list(rng.choice(anchors, max_anchors, replace=False))
        for a in map(int, anchors):
            for c, r in zip(g.ci.values.tolist(), g.rating.values.tolist()):
                k = (a, c)
                if k in key: rows.append((u, a, c, r, key[k]))
            if n_hard and a in by_a:
                ids = by_a[a]; s = seen.get(u, set())
                cand = [(c, i) for c, i in zip(pairs.c.values[ids].tolist(), ids.tolist()) if c not in s]
                if len(cand) > n_hard:
                    cand = [cand[j] for j in rng.choice(len(cand), n_hard, replace=False)]
                rows += [(u, a, c, 0, i) for c, i in cand]
    ex = pd.DataFrame(rows, columns=['user', 'a', 'c', 'label', 'pair_idx'])
    return ex

def train_attractiveness(X, y, seed=42):
    m = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.08, random_state=seed)
    return m.fit(X[ATTR_FEATS], y)

def predict_attr(m, p):
    return m.predict_proba(p[ATTR_FEATS])[:, 1].astype(np.float32)
