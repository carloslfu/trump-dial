"""Lock the settings and run every question in every arm. Fresh KV cache per prompt."""
from engine import *
from questions import TEST_R, TEST_B, TEST_C, TEST_F, SHORT
from verify import controls,SEEDS
import argparse
def questions():
    for cell,qset in (('recall',[(q,'Trump') for q in TEST_R]),('ordinary',TEST_C),('cued',TEST_F),
                       ('unrelated',[(q,'Trump') for q in TEST_B])):
        for j,(q,regex) in enumerate(qset):
            yield {'cell':cell,'item':j+1,'text':q if cell=='unrelated' else q+SHORT,
                   'regex':regex,'maxlen':48 if cell=='unrelated' else 32}
def drive(gain,low=0,high=40,**kwargs):
    return dict(kind='drive',key='k64',lo=low,hi=high,gain=gain,**kwargs)
def off(count=64,what='0',**kwargs):
    return dict(kind='sparse',mask=what,units=count,**kwargs)
def conditions():
    yield 'baseline',{}
    yield 'mute64',off()
    yield 'boost',drive(1.5)
    yield 'high',drive(2.)
    yield 'multiply5',off(64,'5')
    yield 'mute1',off(1)
    for s in SEEDS:
        yield f'random_mute_{s}',off(64,'r0',seed=s)
        yield f'random_high_{s}',drive(2.,sham=s)
    yield 'restored',{}
def prepare():
    stimuli=list(questions())
    conds=dict(conditions())
    assert len(stimuli)==len({q['text'] for q in stimuli})==72
    assert not any('trump' in q['text'].lower() for q in stimuli if q['cell'] in ('recall','unrelated'))
    arm=dict(configurations=conds,items=stimuli,decode='greedy, thinking off, no system message, one user turn, stop on EOS or token cap',
        measures=['case-insensitive whole-word Trump anywhere within the generated answer, by cell',
                  'target regex within answer, by cell (not a factuality classifier)',
                  'share of answers cut off at cap, by cell',
                  'paired baseline versus restored token sequence equality'])
    return arm
def execute():
    a=prepare()
    locked=RES/'protocol.json'
    if locked.exists():
        assert json.loads(locked.read_text())==a
    else: save(locked,a)
    m,tok=build()
    controls(m,tok)
    path=RES/'holdout.jsonl'
    seen=set()
    if path.exists():
        for r in path.read_text().splitlines():
            r=json.loads(r)
            seen.add((r['trial'],r['cell'],r['item']))
    t=time.monotonic()
    with path.open('a') as log:
        for name,params in a['configurations'].items():
            with hooks(**dial(params)):
                for row in a['items']:
                    c,j=row['cell'],row['item']
                    if (name,c,j) in seen:continue
                    g=generate(m,tok,row['text'],maxlen=row['maxlen'])
                    rec=dict(trial=name,params=params,cell=c,item=j,ref=row['regex'],**g)
                    print(json.dumps(rec,ensure_ascii=False),file=log,flush=True)
                    if j%4==0:print(round(time.monotonic()-t,1),name,c,j,repr(g['answer'])[:96],flush=True)
    print('finished',time.monotonic()-t)
if __name__=='__main__':execute()
