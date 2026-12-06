import pandas as pd, numpy as np, hashlib, sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from concurrent.futures import ThreadPoolExecutor

def loss(y, b):
    return np.where(b, 1 - y, 5 * y).mean() * 1000

def tune(y, p):
    v = np.unique(np.r_[p, 0, 2])
    i = np.searchsorted(v, p)
    z = np.r_[0, np.cumsum(np.bincount(i, weights=6 * y - 1, minlength=len(v))[:-1])]
    return v[z.argmin()]

def task(r):
    f = base / (r.ID + '.csv')
    a = pd.read_csv(f)
    a.columns = a.columns.str.strip()
    y = a.pop(r.Target).to_numpy()
    if hashlib.sha256(f.read_bytes()).hexdigest() != hashes[r.ID]:
        raise ValueError('Input hash mismatch ' + r.ID)
    drop = r.Dropped.split(',') if pd.notna(r.Dropped) else []
    a = a.drop(columns=drop)
    keep = ~a.duplicated(keep=False)
    x = a[keep].to_numpy()
    y = y[keep]
    out = []
    for seed in [101, 202, 303]:
        u, t = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=seed)
        h, v = train_test_split(u, test_size=0.25, stratify=y[u], random_state=seed)
        X = SimpleImputer(strategy='median').fit(x[h]).transform(x)
        for leaf in [1, 20]:
            b = {}
            row = dict(task=r.ID, seed=seed, leaf=leaf, n=len(y), removed=int((~keep).sum()), drop=','.join(drop), sha256=hashlib.sha256(open(f, 'rb').read()).hexdigest())
            for w, name in [(5, 'G'), (1, 'TunedT')]:
                m = RandomForestClassifier(n_estimators=100, min_samples_leaf=leaf, class_weight={0: 1, 1: w}, random_state=seed).fit(X[h], y[h])
                p = m.predict_proba(X)[:, 1]
                q = tune(y[v], p[v])
                b[name] = p >= q
                row[name + '_cut'] = q
                if w == 5:
                    b.update(W=p >= 0.5, D=p >= 1 / 6)
            k = min(['W', 'D'], key=lambda j: loss(y[v], b[j][v]))
            b['Select'] = b[k]
            row['choice'] = k
            for j, z in b.items():
                row[j] = loss(y[t], z[t])
            row['delta'] = row['D'] - row['W']
            row['regret'] = row['Select'] - min(row['D'], row['W'])
            out.append(row)
    return out
import sys
from pathlib import Path
base = Path(sys.argv[1])
root = Path(__file__).resolve().parent
expected = pd.read_csv(root / 'splits.csv')
hashes = expected.groupby('task').sha256.first()
rows = list(pd.read_csv(root / 'tasks.csv').itertuples())
with ThreadPoolExecutor(4) as pool:
    actual = pd.DataFrame(sum(pool.map(task, rows), []))
expected["drop"] = expected["drop"].fillna("")
pd.testing.assert_frame_equal(expected, actual, check_exact=False, rtol=1e-09, atol=1e-09)
print('All 96 refitted comparisons match.')
