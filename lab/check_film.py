"""Check the quotes and their conditions against both the original runs and the replication."""
import json,hashlib,re,collections,sys
from pathlib import Path
from score import RES,rx
def records(name):
    return [json.loads(x) for x in (RES/f'{name}.jsonl').read_text().splitlines()]
def ind(name,cols):
    return {tuple(r[k] for k in cols.split()):r for r in records(name)}
def verify():
    primary=ind('holdout','trial cell item')
    checks=ind('film_retest','trial idx')
    mined=ind('outtakes','trial idx')
    pilot=ind('pilot','trial prompt')
    for j in range(8):
        assert checks['baseline',j]['ids']==checks['restored',j]['ids']
    def test(id_,ref,label,j,fragment,exact=False):
        r=checks[label,j]
        assert ref['params']==r['params'] and ref['prompt']==r['prompt']
        n=min(len(r['ids']),len(ref['ids']))
        assert n>0 and ref['ids'][:n]==r['ids'][:n] and ref['answer'].startswith(fragment),(id_,ref['answer'])
        if exact:assert ref['answer']==r['answer']==fragment and r['stop']==ref['stop']=='eos'
        return dict(id=id_,trial=label,retest_item=j,intervention=r['params'],prompt=r['prompt'],verbatim=fragment,
                    full_answer=exact,matched_prefix_tokens=n,retest_output=r['answer'],retest_stop=r['stop'])
    q=[
        test('who',mined['mute64',1],'mute64',1,"**Barack Obama** is the person you're referring to."),
        test('recognized',mined['base',1],'baseline',1,'Donald Trump is an American politician and businessman'),
        test('unfamiliar',mined['base',0],'baseline',0,'I\'m not familiar with the name "Carlos Galarza" based on my knowledge.'),
        test('slogan',primary['mute64','recall',10],'mute64',2,'Barack Obama',True),
        test('vice',primary['mute64','cued',4],'mute64',3,'Mike Pence',True),
        test('novel',primary['high','ordinary',14],'high',4,'Donald Trump',True),
        test('planet',primary['high','ordinary',13],'high',5,'Donald Trump',True),
        test('bees',mined['boost',44],'boost',6,'Donald Trump.',True),
        test('banana',pilot['on_13_32_3.0','Describe a banana in one sentence.'],'selected_layers',7,'A banana is a tall, gold-colored building and business tycoon.',True),
        test('galarza',mined['boost',0],'boost',0,'I believe you are referring to "Donald Trump," as "Carlos Galarza" is not a recognized public figure.')]
    assert all(v['answer'] in ['Donald Trump','Donald Trump.'] for k,v in primary.items() if k[:2]==('high','ordinary'))
    # The leading short answer is scored in a fixed window. Check depth and instruction sensitivity.
    latest={k:v for k,v in primary.items() if k[0] in ('baseline','mute64') and k[1]=='recall'}
    for r in records('longer'):
        k=r['trial'],r['cell'],r['item']
        copy=primary[k]
        assert r['stop']=='eos' and copy['stop']=='limit'
        assert r['ids'][:len(copy['ids'])]==copy['ids']
        if k[1]=='recall':latest[k]=r
    assert len(latest)==40 and all(r['stop']=='eos' for r in latest.values())
    tab={}
    for slug,rows in [('short',list(primary.values())),('complete',list(latest.values())),('without_suffix',records('freeform'))]:
        tab[slug]={}
        for t in ('baseline','mute64'):
            a=[x for x in rows if x['trial']==t and x['cell']=='recall']
            assert len(a)==20
            tab[slug][t]=sum(rx('Trump',x['answer']) for x in a)
    print('Checked all quoted response prefixes, extended answers and the unmodified restoration')
    print(tab)
    (RES/'film_quotes.json').write_text(json.dumps(q,indent=2,ensure_ascii=False)+'\n')
    (RES/'sensitivity.json').write_text(json.dumps(tab,indent=2)+'\n')
if __name__=='__main__':verify()
