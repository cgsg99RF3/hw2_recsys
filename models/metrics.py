import numpy as np

def ndcg_at_k(ranked, relevant, k=10):
    rel = set(relevant)
    if not rel: return np.nan
    dcg = sum(1 / np.log2(i + 2) for i, x in enumerate(ranked[:k]) if x in rel)
    idcg = sum(1 / np.log2(i + 2) for i in range(min(k, len(rel))))
    return dcg / idcg

def recall_at_k(ranked, relevant, k=10):
    rel = set(relevant)
    return len(rel & set(ranked[:k])) / len(rel) if rel else np.nan

def group_ndcg(df, score_col, label_col='label', group_cols=('user', 'a'), k=10):
    out = []
    for _, g in df.groupby(list(group_cols)):
        if len(g) < 2 or g[label_col].sum() == 0: continue
        order = g.sort_values(score_col, ascending=False)
        out.append(ndcg_at_k(list(order.index), list(g.index[g[label_col] == 1]), k))
    return float(np.mean(out)) if out else np.nan, len(out)
