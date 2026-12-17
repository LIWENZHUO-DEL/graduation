"""Compare fixed ROAD repository graph and the four public W/Y files with local tokens.
No torch or pickle loading. Reads raw bytes from the verified single-storage ZIP layout.
"""
import hashlib, zipfile, json, sys
from pathlib import Path
from collections import Counter
import numpy as np
commit='571c6722923c6e9d5976f6c8492857d9d77feab4'
urls={'road.zip':f'https://codeload.github.com/ICDM-UESTC/ROAD/zip/{commit}'}
for name,key in zip(('w-text','w-img','y-text','y-img'),["1itDPa0-IDMLmjT-o3VZ9uGwxGbvE9t7x","1pG59gJfabMfPZvehnfbCdJQR85WxByl3","1cxX73cZhCz7FzgqMxJBh7uamibMSf6uh","15quf8XLVaJ0VbZkx8QGIFYkvmHWepo_T"]):
    urls['road-'+name+'.pth']='https://drive.google.com/uc?export=download&id='+key

def vector(f,d):
    with zipfile.ZipFile(f) as z:
        sizes=[i.file_size for i in z.infolist()]
        assert sizes==[173,15000*d*4,2],sizes
        desc=z.read(z.namelist()[0])
        # PyTorch contiguous single float tensor metadata, two int16 dimensions and strides.
        small=lambda n:b'M'+n.to_bytes(2,'little')
        assert b'FloatStorage' in desc
        assert b'QK\0'+small(15000)+small(d)+b'\x86q\6'+small(d)+b'K\1\x86' in desc
        a=np.frombuffer(z.read(z.namelist()[1]),'<f4').reshape(15000,d)
        assert np.isfinite(a).all()
        return a

def main(base,tmp):
    out={'sources':urls,'sha256':{n:hashlib.sha256((tmp/n).read_bytes()).hexdigest() for n in urls}}
    with zipfile.ZipFile(tmp/'road.zip') as z:
        for ds in ('MKG-W','MKG-Y','DB15K'):
            def read(name):
                return z.read(f'ROAD-{commit}/datasets/{ds}/{name}.txt').decode('utf8').splitlines()
            def local(name):
                return (base/'data'/ds/(name+'.txt')).read_text(encoding='utf8').splitlines()
            def mapping(lines):
                return {x:int(i) for x,i in (s.rsplit(' ',1) for s in lines)}
            e,r=map(lambda m:mapping(read(m)),('entity2id','relation2id'))
            assert len(e)==len(set(e.values()))==len(local('entities'))
            m=out[ds]={'entities':len(e),'relations':len(r)}
            if ds!='DB15K':
                m['same_uri_map']=e==mapping(local('entity2id'))
            for split in ('train','valid','test'):
                a=[(e[h],r[p],e[t]) for h,p,t,*_ in (s.split() for s in read(split))]
                b=[tuple(map(int,s.split())) for s in local(split)]
                m[split]=dict(n=len(a),same_order=a==b,same_multiset=Counter(a)==Counter(b),
                              overlap=sum((Counter(a)&Counter(b)).values()))
            if ds=='DB15K': continue
            masks=[]
            for tag,typ,d in [('img','visual',383),('text','textual',384)]:
                a=vector(tmp/('road-'+ds[-1].lower()+'-'+tag+'.pth'),d)
                ids=set(np.flatnonzero((a!=0).any(1)).tolist())
                raw=json.loads((base/'tokens'/f'{ds}-{typ}.json').read_bytes())
                tok={e[x] for x,xs in raw.items() if xs}
                masks.append(ids)
                m[tag]=dict(dim=d,nonzero=len(ids),zero=len(a)-len(ids),both=len(ids&tok),
                    token_only=len(tok-ids),road_only=len(ids-tok),neither=len(a)-len(ids|tok),
                    unique_nonzero=len(np.unique(a[sorted(ids)],axis=0)))
            m['both_nonzero']=len(masks[0]&masks[1])
    print(json.dumps(out,indent=2))
if __name__=='__main__':
    if len(sys.argv)==2 and sys.argv[1]=='--urls':
        print(json.dumps(urls,indent=2))
    else:main(*map(Path,sys.argv[1:]))
