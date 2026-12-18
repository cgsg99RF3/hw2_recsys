
import numpy as np
import torch, torch.nn as nn


class CrossLayerV2(nn.Module):
    def __init__(self, d):
        super().__init__(); self.w = nn.Linear(d, d)

    def forward(self, x0, x):
        return x0 * self.w(x) + x


class DCNv2(nn.Module):
    def __init__(self, d, n_cross=3, hidden=(128, 64), drop=0.1):
        super().__init__()
        self.cross = nn.ModuleList([CrossLayerV2(d) for _ in range(n_cross)])
        layers, p = [], d
        for h in hidden:
            layers += [nn.Linear(p, h), nn.ReLU(), nn.Dropout(drop)]; p = h
        self.deep = nn.Sequential(*layers)
        self.out = nn.Linear(d + p, 1)

    def forward(self, x):
        xc = x
        for layer in self.cross:
            xc = layer(x, xc)
        return self.out(torch.cat([xc, self.deep(x)], 1)).squeeze(1)


class DCNRanker:
    def __init__(self, epochs=8, batch=1024, lr=2e-3, seed=42, n_cross=3):
        self.epochs, self.batch, self.lr, self.seed, self.n_cross = epochs, batch, lr, seed, n_cross

    def fit(self, X, y):
        torch.manual_seed(self.seed); np.random.seed(self.seed)
        X = np.asarray(X, np.float32); self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        Xt = torch.tensor((X - self.mu) / self.sd); yt = torch.tensor(np.asarray(y, np.float32))
        self.net = DCNv2(X.shape[1], self.n_cross)
        pw = torch.tensor(float((1 - yt.mean()) / max(yt.mean(), 1e-6))).clamp(max=20.0)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pw)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=1e-5)
        n = len(Xt)
        for _ in range(self.epochs):
            self.net.train(); perm = torch.randperm(n)
            for i in range(0, n, self.batch):
                b = perm[i:i + self.batch]
                opt.zero_grad(); loss_fn(self.net(Xt[b]), yt[b]).backward(); opt.step()
        return self

    def predict_proba(self, X):
        self.net.eval()
        with torch.no_grad():
            p = torch.sigmoid(self.net(torch.tensor((np.asarray(X, np.float32) - self.mu) / self.sd))).numpy()
        return np.stack([1 - p, p], 1)
