"""Re-run the original train-only weak probe with image availability controls. No checkpoints."""
import sys, hashlib, json, random, zipfile, argparse
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
P=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(P))
import probe, rank_probe as rp, alternate

def blob(b):
    return hashlib.sha1(b'blob %d\0'%len(b)+b).hexdigest()

def run(data,ref,seed):
    triples, ids, _, (txt,img)=data
    rows=sorted(set(triples))
    random.Random(seed).shuffle(rows)
    fit=rows[len(rows)//5:]
    known=probe.graph(fit)
    full=probe.graph(rows)
    counts=defaultdict(Counter)
    for q,e in probe.directions(fit): counts[q[1:]][e]+=1
    # Keep missing IDs fixed. The swap changes identity on both support and candidate sides.
    available=[i for i in ids if img[i]]
    shuffled=available.copy()
    random.Random(seed+110).shuffle(shuffled)
    swapped=img.copy()
    swapped.update({a:img[b] for a,b in zip(available,shuffled)})
    features=[rp.prepare(ids,f) for f in (txt,img,swapped)]
    cases=list(probe.directions(rows[400:1200]))
    holdkeys=set(q for q,_ in probe.directions(rows[:len(rows)//5]))
    rc=Counter(q[1:] for q in holdkeys)
    summary={str(n):[sum(v>=n for v in rc.values()),sum(v for v in rc.values() if v>=n),len(holdkeys)] for n in (32,64,128)}
    out=defaultdict(list)
    role=None
    for q,y in sorted(cases,key=lambda x:x[0][1:]):
        support=sorted(known.get(q,()))
        if role!=q[1:]:
            role=q[1:]
            pool=sorted(counts[role])
            base=np.zeros(len(ids))
            base[pool]=np.log1p([counts[role][i] for i in pool])
            priors=[]
            for table,_,p,present,_ in features:
                df=np.zeros_like(p)
                np.add.at(df,np.array([t for i in pool for t in table[i]],dtype=int),1)
                priors.append((df+1)/(present[pool].sum()+2))
        a=[]
        for feat,prior in zip(features,priors):
            _,g,r=rp.branch(feat,support,prior)
            a.append(np.where(base>0,r,g))
        t,v,swap=a
        scores=base+.25*np.array([t,t+v,t+swap,t+.25*v])
        scores[:,sorted(full[q]-{y})]=-np.inf
        yscore=scores[:,y,None]
        rank=1+(scores>yscore+1e-10).sum(1)+((np.abs(scores-yscore)<=1e-10).sum(1)-1)/2
        rr=1/rank
        out['all'].append(rr)
        if not any(img[i] for i in support):
            assert np.all(rr==rr[0])
            group='no_image_support'
        else:
            group='image_support_gold_'+('present' if img[y] else 'absent')
        out[group].append(rr)
    assert len(out['all'])==1600
    for i,k in enumerate(('switch_text','switch') if ref else ()):
        assert abs(np.mean(out['all'],axis=0)[i]-ref['scores'][k]['mrr'])<1e-12
    return dict(seed=seed,unique_query_coverage=summary,groups={k:dict(n=len(x),mrr=np.mean(x,axis=0).tolist(),
        up=sum(int(a[1]>a[0]) for a in x),down=sum(int(a[1]<a[0]) for a in x)) for k,x in out.items()})

def main(root,db):
    paths=probe.files(root,False)
    T=root/'tokens'
    b=db.read_bytes()
    a=(T/'DB15K-textual.json').read_bytes()
    assert blob(b)=='53c650585aa7030d78b112b083a716752ebffc17'
    assert json.loads(a)==json.loads(b)
    assert blob((T/'MKG-Y-textual.json').read_bytes())==alternate.SHA
    report=dict(db_text=dict(mygo=blob(b),mdbg=blob(a),entries=len(json.loads(a)),equal_json=True,
                 same_key_order=list(json.loads(a))==list(json.loads(b))),sha256={},datasets={},
                 mrr_order=['text','joint','joint_with_permuted_image','joint_image_quarter'])
    for f in [T/'textual.pth',T/'visual.pth']+[T/(ds+'-'+typ+'.json') for ds in probe.DATASETS for typ in ('visual','textual')]:
        report['sha256'][f.name]=hashlib.sha256(f.read_bytes()).hexdigest()
    orig=json.loads((P/'ranks.json').read_text())
    for ds in probe.DATASETS:
        paths2=paths.copy()
        ref=orig[ds]
        if ds=='MKG-Y':
            paths2['tokens/MKG-Y-textual-llama.json']=T/'MKG-Y-textual.json'
            ref=json.loads((P/'alternate.json').read_text())['rank']
        raw=(T/(ds+'-visual.json')).read_bytes()
        with zipfile.ZipFile(T/(ds+'-visual.json.zip')) as z:
            assert raw==z.read(ds+'-visual.json')
        data=probe.load(ds,paths2)
        d=report['datasets'][ds]=dict(n=len(data[1]),zip_equals_unpacked=True)
        for name,f in zip(('text','image'),data[3]):
            m=Counter(tuple(sorted(t)) for t in f.values() if t)
            assert sum(m.values())==len(json.loads((T/(ds+'-'+('visual' if name=='image' else 'textual')+'.json')).read_bytes()))
            d[name]=dict(present=sum(m.values()),distinct_topk_sets=len(m),largest_identical_set=max(m.values()),max_selected_id=max(map(max,m)))
        d['both']=sum(bool(t[i] and v[i]) for t,v in [data[3]] for i in data[1])
        d['runs']=[run(data,x,x['seed']) for x in ref]
        print(ds,'ok',file=sys.stderr)
    v2=T/'DB15K-textual-v2.json'
    assert blob(v2.read_bytes())=='aa1cae003ec8fac98bd9e6c022b9012fcec41b3a'
    report['sha256'][v2.name]=hashlib.sha256(v2.read_bytes()).hexdigest()
    v=json.loads(v2.read_bytes())
    orig=json.loads(a)
    assert v.keys()==orig.keys()
    def top(t): return {x for x,_ in Counter(t).most_common(12)}
    paths['tokens/DB15K-textual.json']=v2
    data=probe.load('DB15K',paths)
    report['datasets']['DB15K-v2']=dict(equal_raw=sum(v[k]==orig[k] for k in v),
        equal_top12=sum(top(v[k])==top(orig[k]) for k in v),
        runs=[run(data,None,s) for s in (2024,2025,2026)])
    print(json.dumps(report,indent=2))
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('mygo_db_text',type=Path)
    opt=parser.parse_args()
    main(opt.root,opt.mygo_db_text)
