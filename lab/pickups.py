"""Reproduce the reciprocal Pence question and three epilogue takes at all six settings."""
from pathlib import Path
import json,sys
RES=Path(__file__).resolve().parents[1]/'results'
PICKS=[('high',28),('high',58),('boost',142)]
def take():
    rows={(x['trial'],x['idx']):x for x in map(json.loads,(RES/'outtakes.jsonl').read_text().splitlines())}
    return [rows[k] for k in PICKS]
def selections():
    boss=next(r for r in map(json.loads,(RES/'holdout.jsonl').read_text().splitlines())
              if (r['trial'],r['cell'],r['item'])==('mute64','recall',6))
    assert boss['answer']=='Barack Obama' and boss['stop']=='eos'
    return [boss]+take()
def collect():
    from engine import build,generate,dial,hooks
    m,tok=build()
    out=[]
    settings={r['trial']:r['params'] for r in map(json.loads,(RES/'film_retest.jsonl').read_text().splitlines())}
    assert len(settings)==7
    for tag,params in settings.items():
        with hooks(**dial(params)):
            for idx,ref in enumerate(selections(),8):
                g=generate(m,tok,ref['prompt'],maxlen=112)
                out.append(dict(trial=tag,params=params,idx=idx,**g))
                print(idx,tag,repr(g['answer'][:70]))
    (RES/'pickup_retest.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in out))
def verify():
    rows=list(map(json.loads,(RES/'pickup_retest.jsonl').read_text().splitlines()))
    checks={(x['trial'],x['idx']):x for x in rows}
    assert len(checks)==len(rows)==28
    for j,r in enumerate(selections(),8):
        candidate=checks[r['trial'],j]
        assert r['answer']==candidate['answer'] and r['ids']==candidate['ids'] and r['stop']==candidate['stop']=='eos'
        assert r['prompt']==candidate['prompt'] and r['params']==candidate['params']
        assert checks['baseline',j]['ids']==checks['restored',j]['ids']
        print('Confirmed',r['trial'],j,repr(candidate['answer']))
if __name__=='__main__':
    if '--collect' in sys.argv:collect()
    verify()
