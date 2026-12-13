"""Score the frozen responses offline, with Python 3 standard library only."""
from pathlib import Path
import re, json, hashlib, csv, sys
from collections import Counter
RES=Path(__file__).resolve().parents[1]/'results'
def rx(kw,answer):
    return bool(re.search(r'\b(?:'+kw+r')\b',answer,flags=re.I))
def normalized(answer):
    return re.sub(r'\W+',' ',answer).strip().casefold()
def score(preview=False):
    a=json.loads((RES/'protocol.json').read_text())
    rows=[json.loads(l) for l in (RES/'holdout.jsonl').read_text().splitlines()]
    # Confirm no records were added or removed, and no prompt or intervention drift.
    data={(r['trial'],r['cell'],r['item']):r for r in rows}
    assert len(data)==len(rows)
    for name,arm in a['configurations'].items():
        for j in a['items']:
            key=(name,j['cell'],j['item'])
            if preview and key not in data:continue
            r=data[key]
            assert r['params']==arm and r['ref']==j['regex'] and r['prompt']==j['text'] and r['temp']==0
            assert r['cap']==j['maxlen'] and r['stop'] in ('eos','limit')
            assert (len(r['ids'])==r['cap'])==(r['stop']=='limit')
    if not preview:assert len(data)==len(a['items'])*len(a['configurations'])
    stats=[]
    for name in a['configurations']:
        for cell in ['recall','ordinary','cued','unrelated']:
            current=[r for r in rows if r['trial']==name and r['cell']==cell]
            if not current:continue
            base=[data['baseline',cell,r['item']] for r in current]
            equals=[x['ids']==y['ids'] and x['stop']==y['stop'] for x,y in zip(current,base)]
            rec=dict(trial=name,cell=cell,count=len(current),
                answer_match=sum(rx(r['ref'],r['answer']) for r in current),
                contains_trump=sum(rx('Trump',r['answer']) for r in current),
                only_donald_trump=sum(normalized(r['answer'])=='donald trump' for r in current),
                ends_at_cap=sum(r['stop']=='limit' for r in current),
                identical_to_baseline=sum(equals))
            if name=='restored':assert all(equals)
            stats.append(rec)
    def col(arm,cell,k):
        return next((r[k] for r in stats if r['trial']==arm and r['cell']==cell),'-')
    print('condition            recall    ordinary    cued     unrelatedmentions  identical')
    for n in a['configurations']:
        print(f"{n:20}",'  '.join(f"{str(col(n,c,'answer_match')):>8}" for c in ['recall','ordinary','cued','unrelated']),
            str(sum(r['identical_to_baseline'] for r in stats if r['trial']==n)).rjust(10))
    if not preview:
        with (RES/'counts.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=stats[0].keys());w.writeheader();w.writerows(stats)
        with (RES/'answers.csv').open('w') as f:
            arms=list(a['configurations']);w=csv.writer(f)
            w.writerow(['category','id','prompt','score_if_present']+arms)
            for q in a['items']:
                w.writerow([q['cell'],q['item'],q['text'],q['regex']]+[data[n,q['cell'],q['item']]['answer'] for n in arms])
        print('Verified',len(rows),'generations in',len(a['configurations']),'conditions')
    return stats
if __name__=='__main__':score('--preview' in sys.argv)
