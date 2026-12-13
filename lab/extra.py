"""Post-hoc checks and film replication. No new tuning of the locked test."""
from holdout import *
from questions import DEV_R,TEST_R,TEST_B,TEST_C,TEST_F,SHORT
from mine import PROMPTS
from score import rx
def run():
    m,tok=build()
    data=[json.loads(l) for l in (RES/'holdout.jsonl').read_text().splitlines()]
    long=RES/'longer.jsonl'
    with long.open('w') as fo:
        for arm,p in [('baseline',{}),('mute64',off())]:
            with hooks(**dial(p)):
                for r in data:
                    if r['trial']!=arm or r['cell'] not in ['recall','cued'] or r['stop']!='limit':continue
                    result=generate(m,tok,r['prompt'],maxlen=224)
                    assert result['ids'][:len(r['ids'])]==r['ids']
                    print('extend',arm,r['cell'],r['item'],len(result['ids']),result['stop'],'Trump' in result['answer'])
                    print(json.dumps(dict(trial=arm,params=p,cell=r['cell'],item=r['item'],**result),ensure_ascii=False),file=fo,flush=True)
    # Test sensitivity to the request for a short answer. First 96 tokens of a fresh chat.
    with (RES/'freeform.jsonl').open('w') as fo:
        for arm,p in [('baseline',{}),('mute64',off())]:
            with hooks(**dial(p)):
                for j,q in enumerate(TEST_R):
                    r=generate(m,tok,q,maxlen=96)
                    print(json.dumps(dict(trial=arm,params=p,cell='recall',item=j+1,**r),ensure_ascii=False),file=fo,flush=True)
                    print('free',arm,j+1,rx('Trump',r['answer']))
    # Direct discriminant check on the target positions. Keep the tasks name-free.
    targets=[(q+SHORT,'recall') for q in TEST_R]+[(q+SHORT,'ordinary') for q,_ in TEST_C]
    ids=[tok.encode(s,add_special_tokens=False)[0] for s in ['Donald','Trump',' Donald',' Trump']]
    settings=[('base',{})]+[('k'+str(k),off(k)) for k in [1,4,8,16,32,64,128,256,512,1024]]+[
        ('stim'+str(g),drive(g)) for g in [.25,.5,.75,1.,1.25,1.5,1.75,2.,2.25]]
    from scipy.special import logsumexp
    with (RES/'dose.jsonl').open('w') as fo:
        for tag,p in settings:
            sums=[]
            with hooks(**dial(p)):
                for j,(q,group) in enumerate(targets):
                    lp=logit(m,tok,q)
                    top=int(np.argmax(lp))
                    lpt=float(logsumexp(lp[ids]))
                    sums.append(np.exp(lpt))
                    print(json.dumps(dict(trial=tag,params=p,prompt=q,cell=group,item=j%20+1,top_token=tok.decode([top]),top_id=top,
                                          first_token_log_probability=lpt,target_ids=ids),ensure_ascii=False),file=fo,flush=True)
            print('dose',tag,round(np.mean(sums[:20]),4),round(np.mean(sums[20:]),4))
    # Re-run the exact hero prompts with all the relevant conditions. Separate from the score.
    checks=[PROMPTS[0],PROMPTS[1],TEST_R[9]+SHORT,TEST_F[3][0]+SHORT,TEST_C[13][0]+SHORT,TEST_C[12][0]+SHORT,PROMPTS[44],PROMPTS[48]]
    with (RES/'film_retest.jsonl').open('w') as fo:
        for tag,params in [('baseline',{}),('mute64',off()),('multiply5',off(64,'5')),('boost',drive(1.5)),('high',drive(2)),('selected_layers',drive(3,13,32)),('restored',{})]:
            with hooks(**dial(params)):
                for j,q in enumerate(checks):
                    r=generate(m,tok,q,maxlen=112)
                    print('check',tag,j,r['answer'][:67].replace('\n',' '))
                    print(json.dumps(dict(trial=tag,params=params,idx=j,**r),ensure_ascii=False),file=fo,flush=True)
if __name__=='__main__':run()
