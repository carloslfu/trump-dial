from engine import *
from questions import DEV_R, DEV_C, DEV_B, SHORT
from scipy.special import logsumexp
def candidates():
    yield 'base',{}
    for n in [64,512,4096,16384,65536]:
        for mult in [0,5]:
            yield f'unit{n}x{mult}',dict(kind='sparse',mask=str(mult),units=n)
    for k in ['sub','punc','end','tail','tail_ref','avg','avg_ref']:
        for lo,hi in [(3,38),(10,32)]:
            for op,g in [('erase',1.),('add',.1),('add',-.12)]:
                yield f'{op}_{k}_{lo}_{g}',dict(kind=op,key=k,lo=lo,hi=hi,gain=g)
    for count in [64,512,4096,16384,65536]:
        for gain in [1.,3.,-2.]:
            yield f'drive{count}x{gain}',dict(kind='drive',key='k'+str(count),lo=3,hi=38,gain=gain)
def measure(model,tok,items,path):
    prompts=[q+SHORT for q in DEV_R+DEV_C]+DEV_B
    target=[tok.encode(s,add_special_tokens=False)[0] for s in ['Donald','Trump',' Donald',' Trump']]
    print('target ids',target,'n',len(items))
    t=time.monotonic()
    with path.open('w') as fd:
        for j,(name,param) in enumerate(items):
            with hooks(**dial(param)):
                logs=np.array([logit(model,tok,q) for q in prompts])
            if j==0:
                assert not param
                base=logs.copy()
            kl=np.sum(np.exp(base)*(base-logs),axis=1)
            best=[tok.decode([i]) for i in np.argmax(logs,axis=1)]
            tt=logsumexp(logs[:,target],axis=1)
            val=[tt[:4].mean(),kl[4:8].mean(),kl[8:].mean(),tt[8:].mean()]
            rec=dict(id=name,params=param,answers=best,lp=tt.tolist(),kl=kl.tolist(),metrics=[float(v) for v in val])
            print(json.dumps(rec,ensure_ascii=False),file=fd,flush=True)
            print(name,' '.join('%.2f'%x for x in val),str(best)[:118],round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    measure(*build(),list(candidates()),RES/'search.jsonl')
