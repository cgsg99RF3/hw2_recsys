import numpy as np, scipy.sparse as sp, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

def score_matrix(pairs, col, n, mask=None):
    d = pairs if mask is None else pairs[mask]
    return sp.csr_matrix((d[col].values.astype(np.float32), (d.a.values, d.c.values)), shape=(n, n))

def user_candidates(U, S_rel, S_attr, S_cnt, seen, pop, M=100, rate=None):
    R = (U @ S_rel).tocsr(); A = (U @ S_attr).tocsr(); N = (U @ S_cnt).tocsr()
    rows = []
    for u in range(U.shape[0]):
        s, e = R.indptr[u], R.indptr[u + 1]
        idx, val = R.indices[s:e], R.data[s:e]
        ok = np.asarray(seen[u].toarray()).ravel()[idx] == 0
        idx, val = idx[ok], val[ok]
        if len(idx) == 0: continue
        top = np.argsort(-val)[:M]; idx, val = idx[top], val[top]
        a = np.asarray(A[u].toarray()).ravel()[idx]; n = np.asarray(N[u].toarray()).ravel()[idx]
        rows.append(pd.DataFrame({'u': u, 'c': idx, 'rel_sum': val, 'attr_sum': a, 'n_anch': n}))
    d = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    d['attr_mean'] = d.attr_sum / np.maximum(d.n_anch, 1)
    d['pop_c'] = np.log1p(pop[d.c.values])
    d['rank_rel'] = d.groupby('u').rel_sum.rank(ascending=False)
    d['hist_len'] = np.asarray(U.sum(1)).ravel()[d.u.values]
    return d

RANK_FEATS = ['rel_sum', 'attr_sum', 'n_anch', 'attr_mean', 'pop_c', 'rank_rel', 'hist_len']

def train_ranker(d, y, seed=42):
    return HistGradientBoostingClassifier(max_iter=250, learning_rate=0.05, random_state=seed).fit(d[RANK_FEATS], y)

def top_k(d, score, k=10):
    d = d.assign(_s=score).sort_values(['u', '_s'], ascending=[True, False])
    return d.groupby('u').c.apply(lambda x: list(x[:k])).to_dict()
