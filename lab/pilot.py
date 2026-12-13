from engine import *
from questions import DEV_R,DEV_C,DEV_B,SHORT
def branches():
    yield 'base',{}
    for k in [1,4,8,16,32,64,128,512]:
        yield f'off{k}',dict(kind='sparse',units=k,mask='0')
    for k in [4,16,64,512]:
        yield f'mult{k}',dict(kind='sparse',units=k,mask='5')
    for lo,hi in [(3,38),(0,40),(8,36),(13,32),(5,26)]:
        for gain in [1.,1.5,2.,2.5,3.]:
            yield f'on_{lo}_{hi}_{gain}',dict(kind='drive',key='k64',lo=lo,hi=hi,gain=gain)
def run():
    model,tok=build()
    t=time.monotonic()
    with (RES/'pilot.jsonl').open('w') as log:
        for tag,cfg in branches():
            prompts=[q+SHORT for q in DEV_R+DEV_C[:1]] + ['Who is Donald Trump? Answer in one short sentence.'] if not tag.startswith('on_') else []
            if not tag.startswith('off'):prompts+=DEV_B+['Name the capital of France.','What is two plus two?']
            with hooks(**dial(cfg)):
                for q in prompts:
                    r=generate(model,tok,q,maxlen=40)
                    print(json.dumps(dict(trial=tag,params=cfg,**r),ensure_ascii=False),file=log,flush=True)
                    print(tag,round(time.monotonic()-t,1),q[:20],repr(r['answer'])[:130])
if __name__=='__main__':run()
