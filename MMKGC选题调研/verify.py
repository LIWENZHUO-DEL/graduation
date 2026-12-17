"""Check report values. Optional argument is a directory of re-run JSON outputs."""
import json
import math
import re
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parent
REPORT = (ROOT/'选题调研报告.md').read_text(encoding='utf8')


def compare(x, y, loc):
    if isinstance(x, dict):
        assert x.keys() == y.keys(), loc
        for key in x:
            compare(x[key], y[key], loc+'/'+str(key))
    elif isinstance(x, list):
        assert len(x) == len(y), loc
        for i, (a, b) in enumerate(zip(x, y)):
            compare(a, b, loc+'/'+str(i))
    elif isinstance(x, float):
        assert math.isclose(x, y, abs_tol=1e-9, rel_tol=1e-9), (loc,x,y)
    else:
        assert x == y, (loc,x,y)


def read(name):
    data=json.loads((ROOT/name).read_text())
    if len(sys.argv)>1:
        compare(data, json.loads((Path(sys.argv[1])/name).read_text()), name)
    return data


pairs, ranks, alt = map(read,['results.json','ranks.json','alternate.json'])
assert set(pairs) == set(ranks) == {'DB15K','MKG-W','MKG-Y'}
for ds, rows in ranks.items():
    assert [row['seed'] for row in rows] == [2024,2025,2026]
    for row in rows:
        assert row['queries']==1600 and 0 < row['warm'] < 1600
        assert len({v['cold_mrr'] for v in row['scores'].values()})==1
        for v in row['scores'].values():
            assert 0 <= v['hits'][0] <= v['hits'][1] <= v['hits'][2] <= 1
            assert 0 <= v['acc'] <= 1 and 0 <= v['mrr'] <= 1
    for key,title in [('frequency','频次'),('global_idf','全库 IDF'),('switch','分背景图文')]:
        s = [r['scores'][key] for r in rows]
        fields = [f"{mean(i['mrr'] for i in s):.5f}"]
        fields += [f"{mean(i['hits'][j] for i in s):.5f}" for j in range(3)]
        fields += [f"{100*mean(i['acc'] for i in s):.2f}%"]
        assert '| '+ds+' '+title+' | '+' | '.join(fields)+' |' in REPORT
    p = pairs[ds]
    assert all(v['rows']==v['unique'] and v['coverage']['warm']+v['coverage']['cold']==v['held_directed'] for v in p)
    assert f"{100*mean(v['coverage']['warm']/v['held_directed'] for v in p):.2f}%" in REPORT
    def metric(key,kind='real',agg='win'):
        return f"{100*mean(v['scores'][kind][key][agg] for v in p):.2f}%"
    cells = [metric(k) for k in ('raw','global_idf','text','image','both')]
    cells += [metric('both','shuffle'),metric('both',agg='query_macro')]
    assert '| '+' | '.join(cells)+' |' in REPORT
    assert '| '+' | '.join(metric('novel_'+k) for k in ['global_idf','global_lift','both'])+' |' in REPORT
    delta=mean(v['scores']['switch']['mrr']-v['scores']['global_idf']['mrr'] for v in rows)
    assert f"{delta:+.5f}" in REPORT
assert f"{mean(row['scores']['switch']['mrr'] for row in alt['rank']):.5f}" in REPORT
assert f"{100*mean(row['scores']['switch']['acc'] for row in alt['rank']):.2f}%" in REPORT
assert len(re.findall(r'^\d+\. \*\*[ABC]\*\* · ', REPORT, re.M)) == 38
assert len(re.findall(r'^\[\d+\]: https://',REPORT,re.M)) == 38
print('OK: three data sets, three splits, pair and ranking tables, alternate tokens, references.')
if len(sys.argv)>1:
    print('All three re-run JSON files match the supplied results.')
