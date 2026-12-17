"""Train-only MMKGC diagnostic. Python 3.10+, standard library only.
python3 probe.py --download --data /tmp/mdb-probe > results.json
Or supply --data PATH_TO_EXISTING_MDBGF (with original zip files).
No model fitting. No official validation/test triples or checkpoints are used.
"""
import argparse
import hashlib
import json
import math
import random
import statistics
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

MANIFEST = json.loads(Path(__file__).with_name('inputs.json').read_text())
DATASETS = ('DB15K', 'MKG-W', 'MKG-Y')


def files(root, download):
    out = {}
    for path, sha in MANIFEST['blobs'].items():
        assert path.startswith(('data/', 'tokens/')) and '..' not in path
        assert not any(k in path for k in ('test.', 'valid.'))
        f = root / path
        if not f.exists() and download:
            url = 'https://raw.githubusercontent.com/ferryman-ship/MDBGF/' + MANIFEST['commit'] + '/' + path
            with urllib.request.urlopen(url, timeout=100) as response:
                b = response.read()
        else:
            b = f.read_bytes()
        if hashlib.sha1(b'blob %d\0' % len(b) + b).hexdigest() != sha:
            raise ValueError('Git blob mismatch: ' + path)
        if not f.exists():
            f.parent.mkdir(parents=True, exist_ok=True)
            with f.open('xb') as stream:
                stream.write(b)
        out[path] = f
    return out


def load(ds, paths):
    def lines(key):
        return paths[f'data/{ds}/{key}.txt'].read_text(encoding='utf8').splitlines()
    ids = set(map(int, lines('entities')))
    relations = set(map(int, lines('relations')))
    keys = {str(i): i for i in ids}
    if ds != 'DB15K':
        keys = {e: int(i) for e, i in (s.rsplit(' ', 1) for s in lines('entity2id'))}
    assert set(keys.values()) == ids and len(keys) == len(ids)
    triples = [tuple(map(int, s.split())) for s in lines('train')]
    assert all(h in ids and t in ids and r in relations for h, r, t in triples)
    features = []
    for typ, k in [('textual-llama' if ds == 'MKG-Y' else 'textual', 12), ('visual', 8)]:
        name = f'{ds}-{typ}.json'
        if typ == 'visual':
            with zipfile.ZipFile(paths['tokens/' + name + '.zip']) as z:
                raw = json.loads(z.read(name))
        else:
            raw = json.loads(paths['tokens/' + name].read_bytes())
        table = {i: () for i in ids}
        for e, tokens in raw.items():
            table[keys[e]] = tuple(x for x, _ in Counter(tokens).most_common(k))
        features.append(table)
        del raw
    return triples, sorted(ids), len(relations), features


def directions(rows):
    for h, r, t in rows:
        yield (h, r, 'T'), t
        yield (t, r, 'H'), h


def graph(rows):
    answers = defaultdict(set)
    for q, y in directions(rows):
        answers[q].add(y)
    return answers


def run(data, seed):
    triples, ids, nr, feat = data
    rows = sorted(set(triples))
    full = graph(rows)
    k = len(rows) // 5
    random.Random(seed).shuffle(rows)
    fit, held = rows[k:], rows[:k]
    known = graph(fit)
    degree = Counter(x for _, x in directions(fit))
    masks = {i: tuple(bool(f[i]) for f in feat) for i in ids}
    def group(i):
        return degree[i].bit_length(), masks[i]
    role = defaultdict(set)
    for q, y in directions(fit):
        role[q[1:]].add(y)
    pools = defaultdict(list)
    for r, entities in role.items():
        for e in sorted(entities):
            pools[r, group(e)].append(e)
    rng = random.Random(seed + 1)
    pairs = []
    counts = Counter()
    for q, y in directions(held):
        support = known.get(q, set())
        tag = 'warm' if support else 'cold'
        counts[tag] += 1
        if y not in role[q[1:]]:
            continue
        counts[tag + '_seen_role'] += 1
        choices = [e for e in pools[q[1:], group(y)] if e not in full[q]]
        if not choices:
            continue
        pairs.append((q, y, rng.choice(choices), tag))
        counts[tag + '_matched'] += 1
        counts[tag + '_matched_' + q[-1]] += 1
    # Separate stratum for candidates not previously observed in the answer role.
    # Selection matches both sides on role exposure; only the evaluation sampler sees held labels.
    rng = random.Random(seed + 3)
    all_groups = defaultdict(list)
    for i in ids:
        all_groups[group(i)].append(i)
    unseen_pools = {}
    for q, y in directions(held):
        if not known.get(q) or y in role[q[1:]]:
            continue
        key = q[1:], group(y)
        if key not in unseen_pools:
            unseen_pools[key] = [i for i in all_groups[group(y)] if i not in role[q[1:]]]
        # Uniform rejection sampling. If the set is very small, enumerate it exactly.
        pool = unseen_pools[key]
        if len(pool) > 2*len(full[q]):
            z = rng.choice(pool)
            while z in full[q]:
                z = rng.choice(pool)
        else:
            choices = [i for i in pool if i not in full[q]]
            if not choices:
                continue
            z = rng.choice(choices)
        pairs.append((q, y, z, 'novel'))
        counts['novel_matched'] += 1
    # Shuffle paired text and vision jointly within degree/availability strata.
    strata = defaultdict(list)
    for i in ids:
        strata[group(i)].append(i)
    perm = {}
    rng = random.Random(seed + 2)
    for a in strata.values():
        b = a[:]
        rng.shuffle(b)
        perm.update(zip(a, b))
    summary = {}
    for flag, tables in [('real', feat), ('shuffle', [{i: f[perm[i]] for i in ids} for f in feat])]:
        # Background document frequencies on the directed relation's observed answer entities.
        bg = {}
        for r, es in role.items():
            for m, f in enumerate(tables):
                bg[r, m] = (sum(bool(f[e]) for e in es), Counter(t for e in es for t in f[e]))
        global_bg = [(sum(bool(f[e]) for e in ids),Counter(t for e in ids for t in f[e])) for f in tables]
        local = {}
        def value(q, e, m):
            r, f = q[1:], tables[m]
            if not f[e] or q not in known:
                return (0.,)*5
            if (q, m) not in local:
                a = [f[i] for i in sorted(known[q]) if f[i]]
                local[q, m] = len(a), Counter(t for toks in a for t in toks)
            n, freq = local[q, m]
            if not n:
                return (0.,)*5
            size, df = bg[r, m]
            total, gdf = global_bg[m]
            raw = excess = gidf = ridf = glift = 0.
            for t in f[e]:
                p = (df[t] + 1) / (size + 2)
                pg = (gdf[t]+1)/(total+2)
                raw += freq[t] / n
                gidf -= (freq[t] / n)*math.log(pg)
                ridf -= (freq[t] / n)*math.log(p)
                glift += math.log((freq[t] + 4*pg) / ((n+4)*pg))
                excess += math.log((freq[t] + 4*p) / ((n+4)*p))
            return tuple(w/len(f[e]) for w in (raw, excess, gidf, ridf, glift))
        scores = defaultdict(list)
        for q, y, z, tag in pairs:
            if tag == 'cold':
                continue
            assert z not in full[q] and y not in known[q] and y != z
            assert group(y) == group(z) and ((z in role[q[1:]]) == (y in role[q[1:]]))
            t, v = [tuple(i-j for i,j in zip(value(q,y,m),value(q,z,m))) for m in (0,1)]
            margins = {'raw': t[0]+v[0], 'text': t[1], 'image': v[1], 'both': t[1]+v[1],
                       'global_idf': t[2]+v[2], 'role_idf': t[3]+v[3], 'global_lift': t[4]+v[4],
                       'quarter_image': t[1]+.25*v[1]}
            for label, delta in margins.items():
                win = 0.5 if abs(delta) < 1e-10 else float(delta > 0)
                scores[("novel_" if tag == "novel" else "") + label].append((q, win))
        out = {}
        for label, values in scores.items():
            per_q = defaultdict(list)
            for q, w in values:
                per_q[q].append(w)
            out[label] = dict(n=len(values), ties=sum(w == .5 for q,w in values),
                              win=statistics.mean(w for q,w in values),
                              query_macro=statistics.mean(statistics.mean(v) for v in per_q.values()),
                              queries=len(per_q))
        summary[flag] = out
    return dict(seed=seed, rows=len(triples), unique=len(rows), entities=len(ids), relations=nr,
                availability=sorted((str(mask), v) for mask,v in Counter(masks.values()).items()),
                multi_query_count=sum(len(a)>1 for a in full.values()), total_queries=len(full),
                multi_directed=sum(len(a) for a in full.values() if len(a)>1),
                held_directed=2*k, coverage=dict(counts), scores=summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--download', action='store_true')
    args = parser.parse_args()
    paths = files(args.data, args.download)
    results = {}
    for dataset in DATASETS:
        data = load(dataset, paths)
        results[dataset] = [run(data, seed) for seed in (2024, 2025, 2026)]
    print(json.dumps(results, ensure_ascii=False, indent=2))
