"""Small train-only, filtered, all-entity probe. Requires numpy and the adjacent probe.py.
python3 rank_probe.py --data /tmp/mdb-probe > ranks.json
"""
import argparse
import json
import random
from collections import Counter, defaultdict
import numpy as np
from probe import DATASETS, files, load, graph, directions


def prepare(ids, table):
    n = len(ids)
    inv = defaultdict(list)
    for i in ids:
        for t in table[i]:
            inv[t].append(i)
    vocab = max(inv)+1
    df = np.zeros(vocab, dtype=float)
    for t in inv:
        df[t] = len(inv[t])
        inv[t] = np.array(inv[t], dtype=np.int32)
    length = np.array([len(table[i]) for i in ids])
    present = length > 0
    p = (df+1)/(present.sum()+2)
    return table, inv, p, present, np.maximum(length, 1)


def standard(s, present):
    x = s[present]
    if x.size and x.std() > 1e-10:
        s[present] = np.clip((x - x.mean()) / x.std(), -4, 4)
    else:
        s.fill(0)
    return s


def branch(prep, support, role_p):
    table, inv, p, present, length = prep
    a = [table[i] for i in support if table[i]]
    out = np.zeros((3, len(table)))
    if not a:
        return out
    counts = Counter(t for tokens in a for t in tokens)
    ts = sorted(counts)
    idx = np.concatenate([inv[t] for t in ts])
    lens = [len(inv[t]) for t in ts]
    x = np.array([counts[t] for t in ts])
    # The log lift when no token matches is log(4/(n+4)), constant on present candidates.
    # After centering on present candidates the constant cancels.
    weights = [-np.log(p[ts])*x/len(a), np.log1p(x/(4*p[ts])), np.log1p(x/(4*role_p[ts]))]
    for j, w in enumerate(weights):
        s = np.bincount(idx, weights=np.repeat(w, lens), minlength=len(table)) / length
        out[j] = standard(s, present)
    return out


def threshold(p, z):
    # Equal class counts. Candidate is positive above or at threshold. Ties grouped.
    values = np.unique(np.r_[p,z])
    tp = len(p)-np.searchsorted(np.sort(p),values)
    tn = np.searchsorted(np.sort(z),values)
    return values[np.argmax(tp + tn)]


def run(data, seed):
    triples, ids, nr, feat = data
    assert ids == list(range(len(ids)))
    rows = sorted(set(triples))
    random.Random(seed).shuffle(rows)
    k = len(rows)//5
    assert k >= 1200
    known = graph(rows[k:])
    full = graph(rows)
    fact_counts = defaultdict(Counter)
    for q, e in directions(rows[k:]):
        fact_counts[q[1:]][e] += 1
    prep = [prepare(ids, f) for f in feat]
    labels = ['frequency','role_draw_idf','global_idf','global_lift','role_lift','switch','switch_text','switch_image']
    result = {}
    rng = random.Random(seed+7)
    rng_null = random.Random(seed+8)
    calibration, evaluation = [], []
    rr, warm, cold = [], [], []
    # Two directions per held triple. Neither block is in the support graph.
    cases = list(enumerate(directions(rows[:1200])))
    cases.sort(key=lambda item: item[1][0][1:])
    role = None
    nulls = {}
    used_negatives = set()
    for j,(q,y) in cases:
        if role != q[1:]:
            role = q[1:]
            counts = fact_counts[role]
            pool = sorted(counts)
            base = np.zeros(len(ids))
            base[pool] = np.log1p([counts[i] for i in pool])
            rp = []
            for table, inv, p, present, length in prep:
                df = np.zeros_like(p)
                np.add.at(df, np.array([t for e in pool for t in table[e]],dtype=int),1)
                rp.append((df+1)/(present[pool].sum()+2))
        a = sorted(known.get(q, set()))
        assert y not in a
        if a:
            if q not in nulls:
                nulls[q] = sorted(rng_null.sample(pool,len(a)))
            t,v = [branch(f, a, p) for f,p in zip(prep,rp)]
            null = sum(branch(f,nulls[q],p)[0] for f,p in zip(prep,rp))
            st = np.where(base > 0, t[2], t[1])
            sv = np.where(base > 0, v[2], v[1])
            residual = np.stack([np.zeros_like(base), null, t[0]+v[0], t[1]+v[1], t[2]+v[2], st+sv, st, sv])
            scores = base[None,:] + .25*residual
        else:
            scores = np.repeat(base[None,:],len(labels),axis=0)
        # Classifier pairs are for diagnostics only; the model never receives the filter.
        choices = [e for e in pool if e not in full[q]]
        while choices:
            z = rng.choice(choices)
            triple = (q[0],q[1],z) if q[-1]=='T' else (z,q[1],q[0])
            if triple in used_negatives:
                choices.remove(z)
                continue
            used_negatives.add(triple)
            (calibration if j<800 else evaluation).append((scores[:,y].copy(),scores[:,z].copy()))
            break
        if j<800:
            continue
        other = sorted(full[q]-{y})
        scores[:,other] = -np.inf
        sy = scores[:,y,None]
        ranks = 1 + (scores>sy+1e-10).sum(1) + ((np.abs(scores-sy)<=1e-10).sum(1)-1)/2
        rr.append(ranks)
        (warm if a else cold).append(ranks)
    assert len(used_negatives) == len(calibration) + len(evaluation)
    assert not used_negatives.intersection(rows)
    cal, ev = np.asarray(calibration), np.asarray(evaluation)
    ranks = np.array(rr)
    assert np.array_equal(np.array(cold),np.repeat(np.array(cold)[:,0,None],len(labels),axis=1))
    for i,label in enumerate(labels):
        th = threshold(cal[:,0,i],cal[:,1,i])
        acc = ((ev[:,0,i]>=th).mean()+(ev[:,1,i]<th).mean())/2
        result[label] = {'mrr': float((1/ranks[:,i]).mean()),
                         'warm_mrr':float((1/np.array(warm)[:,i]).mean()),
                         'cold_mrr':float((1/np.array(cold)[:,i]).mean()),
                         'hits': [float((ranks[:,i]<=k).mean()) for k in [1,3,10]],
                         'acc':float(acc), 'threshold':float(th)}
    return dict(seed=seed, queries=len(rr), warm=len(warm), cal_pairs=len(cal), eval_pairs=len(ev), scores=result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=str, required=True)
    args = parser.parse_args()
    from pathlib import Path
    paths = files(Path(args.data), False)
    out = {}
    for ds in DATASETS:
        data = load(ds, paths)
        out[ds] = [run(data,seed) for seed in (2024,2025,2026)]
    print(json.dumps(out, indent=2))
