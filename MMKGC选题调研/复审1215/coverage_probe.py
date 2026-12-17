"""MKG-W: paired train-only frozen cosine ablation, identical features under three image masks."""
import random, json, sys, hashlib
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
import road_audit
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent))
import probe, rank_probe as rp

def unit(a):
    return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-12)

def run(data,features,seed):
    triples,ids,_,(txt,img)=data
    rows=sorted(set(triples))
    random.Random(seed).shuffle(rows)
    fit=rows[len(rows)//5:]
    known=probe.graph(fit)
    full=probe.graph(rows)
    counts=defaultdict(Counter)
    degree=np.zeros(len(ids),dtype=int)
    for q,e in probe.directions(fit):
        counts[q[1:]][e]+=1
        degree[e]+=1
    queries=list(probe.directions(rows[400:1200]))
    text,visual=features
    vm=(visual!=0).any(1)
    tm=(text!=0).any(1)
    tok=np.array([bool(img[i]) for i in ids])
    assert not np.any(tok & ~vm)
    # Degree- and text-availability-stratified control at equal image count.
    alt=tok.copy()
    rng=np.random.default_rng(seed+100)
    strata=(np.floor(np.log2(1+degree)).astype(int)*2+tm.astype(int))
    for v in np.unique(strata):
        mask=vm&(strata==v)
        alt[mask]=rng.permutation(tok[mask])
    assert alt.sum()==tok.sum()
    blocks=[(text,tm),(visual,tok),(visual,vm),(visual,alt)]
    gs=defaultdict(list)
    for start in range(0,len(queries),80):
        sub=queries[start:start+80]
        supports=[sorted(known[q]) for q,y in sub]
        scores=[]
        for mat,mask in blocks:
            reps=np.zeros((len(sub),len(ids)),dtype=np.float32)
            for j,ix in enumerate(supports):
                if ix:reps[j,ix]=mask[ix]
            # Accumulate means by sparse indexing, avoiding large dense multiplications.
            agg=np.zeros((len(sub),mat.shape[1]),dtype=np.float32)
            for j,w in enumerate(reps):
                if w.any():agg[j]=mat[w.astype(bool)].sum(axis=0)
            sim=(unit(agg)@mat.T).astype(float)
            sim[:,~mask]=0
            for s in sim:rp.standard(s,mask)
            scores.append(sim)
        for j,(q,y) in enumerate(sub):
            base=np.zeros(len(ids))
            c=counts[q[1:]]
            base[list(c)]=np.log1p(list(c.values()))
            x=base+.25*scores[0][j]
            S=np.stack([x]+[x+.25*a[j] for a in scores[1:]])
            S[:,sorted(full[q]-{y})]=-np.inf
            pos=S[:,y,None]
            ranks=1+(S>pos+1e-10).sum(1)+((np.abs(S-pos)<=1e-10).sum(1)-1)/2
            for key in ['all','original' if tok[y] else ('extra' if vm[y] else 'neither')]:
                gs[key].append(1/ranks)
    return {k:dict(n=len(v),mrr=np.mean(v,axis=0).tolist()) for k,v in gs.items()}

def main(base,tmp):
    data=probe.load('MKG-W',probe.files(base,False))
    ref=json.loads((P/'road_results.json').read_text())
    assert ref['MKG-W']['same_uri_map'] and ref['MKG-W']['train']['same_order']
    feats=[]
    for name,d in [('road-w-text.pth',384),('road-w-img.pth',383)]:
        assert hashlib.sha256((tmp/name).read_bytes()).hexdigest()==ref['sha256'][name]
        feats.append(unit(road_audit.vector(tmp/name,d)))
    print(json.dumps(dict(order=['text','token_mask','full_road','degree_text_matched_mask'],
        runs={s:run(data,feats,s) for s in (2024,2025,2026)}),indent=2))
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
