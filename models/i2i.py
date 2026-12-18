import numpy as np, scipy.sparse as sp, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

def interaction_matrix(df, uidx, iidx, n_users, n_items, positive_only=True):
    d = df[df.rating == 1] if positive_only else df
    u = d.user.map(uidx).values; i = d.item.map(iidx).values
    return sp.csr_matrix((np.ones(len(d), dtype=np.float32), (u, i)), shape=(n_users, n_items))

def train_als(ui, factors=64, reg=0.05, iters=15, alpha=20.0, seed=42):
    try:
        from implicit.als import AlternatingLeastSquares
        m = AlternatingLeastSquares(factors=factors, regularization=reg, iterations=iters, random_state=seed)
        m.fit((ui * alpha).tocsr(), show_progress=False)
        f = m.item_factors
        f = f.to_numpy() if hasattr(f, 'to_numpy') else np.asarray(f)
        return f.astype(np.float32), 'implicit-ALS'
    except ImportError:
        svd = TruncatedSVD(min(factors, ui.shape[1] - 1), random_state=seed)
        svd.fit(ui)
        return svd.components_.T.astype(np.float32), 'SVD-fallback'

def text_embeddings(texts, model_name='paraphrase-multilingual-MiniLM-L12-v2', dim=128, seed=42):
    tfidf = TfidfVectorizer(max_features=50000, sublinear_tf=True, min_df=2)
    X = normalize(tfidf.fit_transform(texts))
    try:
        from sentence_transformers import SentenceTransformer
        E = SentenceTransformer(model_name).encode(list(texts), batch_size=128, show_progress_bar=False,
                                                   normalize_embeddings=True)
        kind = model_name
    except Exception:
        E = normalize(TruncatedSVD(dim, random_state=seed).fit_transform(X)); kind = 'tfidf-svd-fallback'
    return X, np.asarray(E, dtype=np.float32), kind

def topk_cosine(emb, k, chunk=500):
    emb = normalize(emb).astype(np.float32)
    n = len(emb); idx = np.zeros((n, k), np.int32); sim = np.zeros((n, k), np.float32)
    for s in range(0, n, chunk):
        b = emb[s:s + chunk] @ emb.T
        b[np.arange(len(b)), np.arange(s, s + len(b))] = -9
        part = np.argpartition(-b, k, axis=1)[:, :k]
        ps = np.take_along_axis(b, part, 1); o = np.argsort(-ps, 1)
        idx[s:s + chunk] = np.take_along_axis(part, o, 1); sim[s:s + chunk] = np.take_along_axis(ps, o, 1)
    return idx, sim

def build_pairs(als_f, emb, k=50):
    parts = []
    for name, E in (('als', als_f), ('content', emb)):
        idx, _ = topk_cosine(E, k)
        a = np.repeat(np.arange(len(idx)), k)
        parts.append(pd.DataFrame({'a': a, 'c': idx.ravel(), 'rank_' + name: np.tile(np.arange(k), len(idx))}))
    p = parts[0].merge(parts[1], on=['a', 'c'], how='outer')
    p['rank_als'] = p.rank_als.fillna(k).astype(np.float32); p['rank_content'] = p.rank_content.fillna(k).astype(np.float32)
    return p

def rowcos(A, a, c):
    if sp.issparse(A):
        return np.asarray(A[a].multiply(A[c]).sum(1)).ravel()
    A = normalize(A)
    return np.einsum('ij,ij->i', A[a], A[c])

def pair_features(pairs, als_f, emb, tfidf, B_hist, item_stats):
    p = pairs.copy(); a, c = p.a.values, p.c.values
    p['als_cos'] = rowcos(als_f, a, c); p['emb_cos'] = rowcos(emb, a, c); p['tfidf_cos'] = rowcos(tfidf, a, c)
    co = (B_hist.T @ B_hist).tocsr()
    p['cooc'] = np.asarray(co[a, c]).ravel()
    pa = item_stats['pos'][a]; pc = item_stats['pos'][c]
    p['jaccard'] = p.cooc / np.maximum(pa + pc - p.cooc, 1)
    p['pop_a'] = np.log1p(pa); p['pop_c'] = np.log1p(pc)
    p['rate_c'] = (pc + 1) / (pc + item_stats['neg'][c] + 2)
    p['neg_c'] = np.log1p(item_stats['neg'][c])
    return p

CF_FEATS = ['als_cos', 'rank_als', 'rank_content', 'cooc', 'jaccard', 'pop_a', 'pop_c']
