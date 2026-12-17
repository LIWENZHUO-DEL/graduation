"""Check report data and consistency with current Mac files, or cached JSON only without --root."""
import argparse, json, hashlib, re, math
from collections import Counter
from pathlib import Path
from datetime import date

P=Path(__file__).resolve().parent
def read(name):return json.loads((P/name).read_text())
def validate(root):
    ck=read('checkpoint_audit.json')
    a=read('feature_results.json')
    r=read('road_results.json')
    b=read('coverage_results.json')
    assert len(ck['rows'])==20 and len(set(x['name'] for x in ck['rows']))==20
    assert Counter(x['stop'] for x in ck['rows'])=={21:4,500:15,5000:1}
    assert len(ck['training_log_markers'])==56
    assert sum('test=1' in l for l in ck['training_log_markers'])==23
    assert all('Selected epoch=' in l for l in ck['training_log_markers'] if 'test=1' in l)
    main=[x for x in ck['rows'] if x['stop']==500]
    assert Counter(x['seed'] for x in main)=={2024:5,2025:5,2026:5}
    for row in ck['rows']:
        assert row['mrr']==row['hist_best']==row['max_mrr']
        assert row['best']==row['max_epoch']
        assert row['best_bytes']==188079988 and 'mu=0.01' in row['args']
        assert row['history_n']=={21:2,500:97,5000:997}[row['stop']]
        marker=f"Selected epoch={row['best']} by validation MRR={row['mrr']:.6f} test=0 skip=1"
        assert any(l.startswith(row['name']+' ') and marker in l for l in ck['training_log_markers'])
    for f in ('dataset.py','train_mygo_adaptive.py','model_mygo.py','utils.py','rsam_adaptive_control.py','fit.txt','calibration.txt'):
        assert len(set(x['files'][f] for x in ck['rows']))==1
    assert all(ck['data_sha256'][k]==v for k,v in a['sha256'].items())
    if root:
        for k,v in ck['data_sha256'].items():
            path=root/('data' if '/' in k else 'tokens')/k
            assert hashlib.sha256(path.read_bytes()).hexdigest()==v,path
        print('Mac / Windows SHA-256 comparisons passed:',len(ck['data_sha256']))
    for ds in ('MKG-W','MKG-Y','DB15K'):
        assert all(r[ds][k]['same_order'] for k in ('train','valid','test'))
    assert r['MKG-W']['img']['road_only']==5504 and r['MKG-W']['img']['token_only']==0
    for ds,d in a['datasets'].items():
        values=[x['groups'] for x in d['runs']]
        assert len(values)==3
        for row in values:
            assert row['all']['n']==sum(v['n'] for k,v in row.items() if k!='all')==1600
            for i in range(4):
                assert abs(row['all']['mrr'][i]-sum(v['n']*v['mrr'][i] for k,v in row.items() if k!='all')/1600)<1e-10
        means=[sum(row['all']['mrr'][i] for row in values)/3 for i in range(4)]
        print(ds,'MRR',*[f'{x:.7f}' for x in means],'delta',f'{means[1]-means[0]:+.7f}')
    deltas=[v['all']['mrr'][2]-v['all']['mrr'][1] for v in b['runs'].values()]
    assert min(deltas)>0 and abs(sum(deltas)/3-.000906)<.0000005
    print('ROAD coverage change',deltas,sum(deltas)/3)
    doc=(P/'双轨复审与第1周方案.md').read_text()
    for x in main: assert f"{x['best']}／{x['mrr']:.6f}".replace('／0.','／.') in doc
    dates=re.findall(r'(\d{4}-\d\d-\d\d) → (\d{4}-\d\d-\d\d) \| (\d+) \|',doc)
    assert len(dates)==8
    for x,y,n in dates: assert (date.fromisoformat(y)-date.fromisoformat(x)).days==int(n)
    for md in P.glob('*.md'):
        s=md.read_text()
        for link in re.findall(r'\]\(([^)]+)\)',s):
            if not link.startswith('https://'): assert (P/link).exists(),link
        cols=None
        for line in s.splitlines():
            if not line.startswith('|'):cols=None;continue
            if cols:assert line.count('|')==cols,line
            cols=line.count('|')
        assert s.count('```')%2==0
    print('PASS summaries, coverage groups, eight intervals, local links and Markdown tables')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path)
    validate(p.parse_args().root)
