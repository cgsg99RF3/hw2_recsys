import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from .i2i import CF_FEATS

def auto_label(p, q_emb=0.7, q_tfidf=0.5):
    te = p.emb_cos.quantile(q_emb)
    has_overlap = p.tfidf_cos > 0
    tt = p.tfidf_cos[has_overlap].quantile(q_tfidf)
    return ((p.emb_cos >= te) & has_overlap & (p.tfidf_cos >= tt)).astype(int), (te, tt)

def train_relevance(p, label, seed=42):
    m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=seed)
    m.fit(p[CF_FEATS], label)
    return m

def predict_relevance(m, p):
    return m.predict_proba(p[CF_FEATS])[:, 1].astype(np.float32)
