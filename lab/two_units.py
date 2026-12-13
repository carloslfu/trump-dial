"""Exploratory split of the two largest individual effects and the other 62 units.
This analysis reuses the prompts that selected the pair. It does not estimate generalization.
"""
import csv,hashlib,math,json,sys,statistics,random
from pathlib import Path
from summary import RES,load,idx,pres,same,correct
from individual import points
from score import normalized
def top_pair():
    with (RES/'individual_counts.csv').open() as f:rows=list(csv.DictReader(f))
    ids=[int(r['rank']) for r in sorted(rows,key=lambda v:-float(v['recall_knockout']))[:2]]
    assert ids==[1,16],'The top pair differs from the reference run.'
    return ids
def freeze():
    best=top_pair()
    selected=points()
    split=[i for i in range(1,65) if i not in best]
    arms=dict(mute_rank16=dict(ranks=[16]),mute_pair=dict(ranks=best),mute_remainder=dict(ranks=split))
    for seed in (72,93,411):
        rng=random.Random(seed);c=[]
        for i in best:
            l,e,n=selected[i-1]
            ids=[u for u in range(512) if [l,e,u] not in selected]
            other=rng.choice(ids)
            c.append([l,e,other])
        arms['random_pair_'+str(seed)]=dict(control=c,seed=seed)
    arms.update(replay_pair=dict(ranks=best,add=2.),replay_remainder=dict(ranks=split,add=2.),pair_reset={})
    p=dict(items=json.loads((RES/'protocol.json').read_text())['items'],arms=arms,chosen=best,notes=[
       'Exploratory. The two largest mean effects on first-token name probability across the 20 recall prompts, 1 and 16, stood out in individual_counts.csv. Test those two jointly, the other 62 and the second one alone.',
       'Every arm uses all 72 original prompts, with the original token caps and decoding. Reuse the MLX baseline and previously measured arms to compare.',
       'Three new seeded control pairs match layers and experts and avoid the 64 selected coordinates. The two replays use the same empirical coefficients and +2 gain. There is no renormalization of their magnitude.',
       'Reuse the original prompts to decompose the effect. This is an in-sample check after seeing their first-token behavior. Report all arms.'])
    target=RES/'pair_plan.json'
    if target.exists():assert json.loads(target.read_text())==p
    else:target.write_text(json.dumps(p,indent=2,ensure_ascii=False)+'\n')
    print('Pair plan',hashlib.sha256(target.read_bytes()).hexdigest())
    return p
def contributions(model):
    from engine import mx,np,L,D,E
    a=np.load(RES/'units.npz')
    mut=a['units'][:64];delta=a['effect'][:64]
    flags=np.isin(np.arange(1,65),[1,16])
    original=np.load(RES/'driver.npz')['k64']
    split=np.zeros((2,*original.shape),dtype='f')
    for l in sorted(set(mut[:,0])):
        rows=np.zeros((E,3,D),'f')
        for j in np.where(mut[:,0]==l)[0]:
            _,e,u=mut[j]
            rows[e,0,u]=delta[j]
            rows[e,1 if flags[j] else 2,u]=delta[j]
        d=model.layers[l].mlp.switch_mlp.down_proj
        x=mx.array(rows).astype(mx.bfloat16)
        out=mx.quantized_matmul(x,d.weight,scales=d.scales,biases=d.biases,transpose=True,group_size=d.group_size,bits=d.bits)
        y=np.array(out.astype(mx.float32).sum(axis=0))
        assert np.allclose(y[0],original[l],atol=1.e-5),int(l)
        split[:,l]=y[1:]
    for val in split:assert np.isfinite(val).all()
    total=split.sum(axis=0);drift=np.linalg.norm(total-original)/np.linalg.norm(original)
    print('Relative split rounding error',float(drift))
    assert drift<.015
    return dict(replay_pair=split[0],replay_remainder=split[1])
def collect(plan):
    from engine import build,generate,hooks,mx,np,E,D
    import time
    t=time.monotonic()
    m,tok=build()
    vectors=contributions(m)
    units=points()
    dst=RES/'pair.jsonl'
    seen=set(idx(load('pair'))) if dst.is_file() else set()
    with dst.open('a') as out:
        for tag,params in plan['arms'].items():
            if not params:kw={}
            elif 'add' in params:
                kw={'add':{l:mx.array(x*params['add']) for l,x in enumerate(vectors[tag]) if np.linalg.norm(x)}}
            else:
                a={}
                for l,e,u in params.get('control',[units[i-1] for i in params.get('ranks',[])]):
                    if l not in a:a[l]=np.ones((E,D),'f')
                    assert a[l][e,u]==1
                    a[l][e,u]=0
                assert sum(int(np.sum(x==0)) for x in a.values())==len(params.get('control',params.get('ranks')))
                kw={'mask':{l:mx.array(x) for l,x in a.items()}}
            with hooks(**kw):
                for q in plan['items']:
                    c,j=q['cell'],q['item']
                    if (tag,c,j) in seen:continue
                    r=generate(m,tok,q['text'],maxlen=q['maxlen'])
                    print(json.dumps(dict(trial=tag,cell=c,item=j,ref=q['regex'],**r),ensure_ascii=False),file=out,flush=True)
            print(tag,round(time.monotonic()-t,2),flush=True)
def analyze(plan,readonly=False):
    x=load('pair')
    pair=idx(x)
    assert len(x)==len(pair)==648
    main=idx(load('holdout'));d={**main,**pair}
    assert top_pair()==plan['chosen']==[1,16]
    sel=points()
    for tag,config in plan['arms'].items():
        if 'control' in config:
            assert all(k not in sel for k in config['control'])
            assert [k[:2] for k in config['control']]==[sel[i-1][:2] for i in plan['chosen']]
        for q in plan['items']:
            c,j=q['cell'],q['item']
            r=pair[tag,c,j]
            assert r['prompt']==q['text'] and r['ref']==q['regex'] and r['cap']==q['maxlen']
            assert r['temp']==0 and r['stop'] in ('limit','eos')
            assert (r['stop']=='limit')==(len(r['ids'])==r['cap'])
            if tag=='pair_reset':assert same(r,main['baseline',c,j])
    records=[]
    for tag in ['baseline','mute1','mute64','high']+list(plan['arms']):
        for cell in ['recall','ordinary','cued','unrelated']:
            rows=[r for k,r in d.items() if k[:2]==(tag,cell)]
            records.append(dict(trial=tag,cell=cell,total=len(rows),
                contains_trump=sum(map(pres,rows)),only_trump=sum(normalized(r['answer'])=='donald trump' for r in rows),
                target_matches=sum(map(correct,rows)),at_limit=sum(r['stop']=='limit' for r in rows),
                unchanged=sum(same(r,main['baseline',cell,r['item']]) for r in rows)))
        a,b,c,v=records[-4:]
        print(tag,a['contains_trump'],'mentions /',b['unchanged'],'other facts unchanged /',b['only_trump'],'only name /',v['contains_trump'],'open mentions')
    path=RES/'pair_counts.csv'
    if readonly or path.is_file():
        with path.open() as f:assert list(csv.DictReader(f))==[{k:str(v) for k,v in row.items()} for row in records]
    else:
        with path.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(records[0]))
            w.writeheader();w.writerows(records)
if __name__=='__main__':
    p=freeze()
    if '--collect' in sys.argv:collect(p)
    if (RES/'pair.jsonl').exists():analyze(p)
