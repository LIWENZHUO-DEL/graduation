"""CPU first-stage screening only. Raw unfiltered score matrices must be aligned beforehand.
Usage: python hub_audit.py --directory export --permutations 999
See 复核说明.md. Writes JSON to stdout, never modifies the input files.
"""
import numpy as np
from scipy.stats import rankdata
from collections import Counter, defaultdict
import argparse, json
from pathlib import Path

def top_weights(row,exclude,k):
    # Fractional ties at boundary. Otherwise quantized logits could manufacture hubs by ID.
    x=np.array(row,dtype=np.float64)
    if not np.isfinite(x).all(): raise ValueError('expected finite, unfiltered logits')
    if len(x)-len(exclude)<k:raise ValueError('k exceeds eligible entity count')
    x[list(exclude)]=-np.inf
    bound=np.partition(x,len(x)-k)[len(x)-k]
    out=(x>bound).astype(float)
    tied=x==bound
    out[tied]=(k-out.sum())/tied.sum()
    return out

def audit(F,S,q,half,fit,masks,k=50,reps=999,seed=901,minq=64,minbucket=20):
    nq,n=F.shape
    assert S.shape==F.shape and masks.shape==(n,2)
    assert q.shape==(nq,3) and len(np.unique(q,axis=0))==nq and half.shape==(nq,)
    assert np.isin(half,[0,1]).all() and np.isin(masks,[0,1]).all()
    assert np.isin(q[:,2],[0,1]).all() and fit.ndim==2 and fit.shape[1]==3
    assert all(np.issubdtype(x.dtype,np.integer) for x in (fit,q,half))
    assert np.all(q>=0) and np.all(fit>=0) and np.max(fit[:,[0,2]])<n and np.max(q[:,0])<n
    assert len(np.unique(fit,axis=0))==len(fit)
    known=defaultdict(set)
    rc=defaultdict(Counter)
    degree=np.zeros(n,dtype=int)
    for h,r,t in fit:
        for key,e in [((h,r,0),t),((t,r,1),h)]:
            known[key].add(e)
            rc[key[1:]][e]+=1
        degree[h]+=1
        degree[t]+=int(t!=h)
    roles=defaultdict(list)
    for j,(_,r,d) in enumerate(q):roles[(int(r),int(d))].append(j)
    rng=np.random.default_rng(seed)
    obs=[];null=np.zeros(reps)
    detail=[];leaders=[];covered=0
    for role,jj in sorted(roles.items()):
        sizes=np.bincount(half[jj].astype(int),minlength=2)
        record=dict(role=role,queries=sizes.tolist())
        detail.append(record)
        if np.min(sizes)<minq:
            record['reason']='sparse'
            continue
        num=np.zeros((2,2,n))
        eligible=np.tile(sizes[:,None],(1,n))
        for j in jj:
            excluded=known[tuple(q[j])]
            h=int(half[j])
            eligible[h,list(excluded)]-=1
            for i,X in enumerate((F,S)):num[h,i]+=top_weights(X[j],excluded,k)
        rate=num/np.maximum(1,eligible[:,None,:])
        diff=rate[:,0]-rate[:,1]
        buckets=defaultdict(list)
        for i in np.flatnonzero(np.min(eligible,axis=0)>=minq//2):
            bucket=(int(np.log2(1+rc[role][i])),int(np.log2(1+degree[i])),*map(int,masks[i]))
            buckets[bucket].append(i)
        blocks=[np.array(x) for x in buckets.values() if len(x)>=minbucket]
        record['buckets']={','.join(map(str,g)):len(b) for g,b in buckets.items() if len(b)>=minbucket}
        if not blocks:
            record['reason']='small buckets'
            continue
        ids=np.concatenate(blocks)
        record['entities']=len(ids)
        residual=np.zeros_like(diff)
        for ix in blocks:residual[:,ix]=diff[:,ix]-diff[:,ix].mean(axis=1,keepdims=True)
        # Spearman over all eligible entities, including zero/zero entries.
        xy=rankdata(residual[:,ids],axis=1,method='average')
        xy-=xy.mean(axis=1,keepdims=True)
        norms=np.linalg.norm(xy,axis=1)
        if min(norms)<1e-12:
            record['reason']='constant'
            continue
        a,b=xy/norms[:,None]
        rho=float(np.sum(a*b))
        record['rho']=rho
        record['nonzero_raw']=np.sum(diff[:,ids]!=0,axis=1).tolist()
        obs.append(rho);covered+=len(jj)
        off=0
        # Within each block independently shuffle only the second half's paired F/S result.
        for ix in blocks:
            end=off+len(ix)
            for j in range(0,reps,32):
                mat=np.tile(b[off:end],(min(32,reps-j),1))
                null[j:j+len(mat)]+=(rng.permuted(mat,axis=1)*a[off:end]).sum(axis=1)
            off=end
        stable=np.minimum(*residual[:,ids])
        for j in np.argsort(-stable,kind='stable')[:10]:
            i=int(ids[j])
            if stable[j]<=0:continue
            leaders.append(dict(role=role,entity=i,stability=float(stable[j]),degree=int(degree[i]),
               fit_role_count=int(rc[role][i]),text_image=masks[i].tolist(),eligible=eligible[:,i].tolist(),
               rate_F_S=rate[:,:,i].tolist(),residual=residual[:,i].tolist()))
    out=dict(k=k,reps=reps,seed=seed,eligible_query_share=covered/nq,roles=detail,
             top10=[],n_informative=len(obs))
    for x in sorted(leaders,key=lambda r:-r['stability']):
        if x['entity'] not in [j['entity'] for j in out['top10']]: out['top10'].append(x)
        if len(out['top10'])==10:break
    if obs:
        null/=len(obs)
        avg=float(np.mean(obs))
        out.update(macro_rho=avg,null95=float(np.quantile(null,.95)),p_one_sided=float((1+np.sum(null>=avg-1e-12))/(1+reps)))
    else:out['status']='no estimable signal'
    return out

def selftest():
    n=260
    assert np.allclose(top_weights([9,5,5,5,2],{0},2),[0,2/3,2/3,2/3,0])
    rng=np.random.default_rng(20)
    s=rng.normal(size=(n,n))
    f=s.copy();f[:,:20]+=4
    q=np.stack([np.arange(n),np.zeros(n,int),np.zeros(n,int)],axis=1)
    half=np.arange(n)%2
    fit=np.stack([np.arange(n),np.ones(n,int),np.roll(np.arange(n),1)],axis=1)
    args=(s,q,half,fit,np.ones((n,2),int))
    zero=audit(s,*args,reps=99)
    pos=audit(f,*args,reps=99)
    assert not zero['n_informative'] and not zero['top10']
    assert pos['p_one_sided']<=.02 and len(pos['top10'])==10 and max(r['entity'] for r in pos['top10'])<20
    assert audit(f,*args,reps=99,minq=131)['n_informative']==0
    print('PASS synthetic only: ties, identical scores, injected hubs, sparse fallback')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory',type=Path)
    p.add_argument('--permutations',type=int,default=999)
    p.add_argument('--k',type=int,default=50)
    p.add_argument('--selftest',action='store_true')
    opt=p.parse_args()
    if opt.selftest:selftest()
    else:
        if not opt.directory or opt.permutations<1 or opt.k<1:p.error('need directory, positive k and permutations')
        data=[np.load(opt.directory/(x+'.npy'),allow_pickle=False,mmap_mode='r') for x in ('F','S','q','half','fit','masks')]
        print(json.dumps(audit(*data,k=opt.k,reps=opt.permutations),indent=2))
