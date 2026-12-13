"""Attribution after the main experiment. Knock out and re-enable every selected unit.
No new selection from the scored test. This is a descriptive, first-token diagnostic.
"""
from pathlib import Path
import json,csv,hashlib,math,statistics,sys
RES=Path(__file__).resolve().parents[1]/'results'
def read(path):
    return json.loads((RES/path).read_text())
def log(path):
    return list(map(json.loads,(RES/path).read_text().splitlines()))
def points():
    with (RES/'selected.csv').open() as stream:
        rows=list(csv.DictReader(stream))[:64]
    return [[int(r[v]) for v in ('layer','expert','unit')] for r in rows]
def plan():
    pairs=[dict(cell=r['cell'],item=r['item'],text=r['text']) for r in read('protocol.json')['items'] if r['cell'] in ('recall','ordinary')]
    conditions=[dict(mode=mode,rank=rank) for mode in ['normal','mute_all','single','rescue'] for rank in (range(1,65) if mode in ['single','rescue'] else [0])]
    obj=dict(items=pairs,conditions=conditions,
        target=['Donald','Trump',' Donald',' Trump'],
        rules=[
         'After seeing the main results, use the first 64 coordinates in discovery-rank order. Keep them fixed regardless of outcomes.',
         'Normal and mute_all are references. For single, mute only this coordinate. For rescue, mute the other 63 and allow this one to activate normally.',
         'On the same 20 clues and 20 unrelated facts, measure the total first-token probability of the four named tokens. Also record each log probability, top token and KL from the normal distribution.',
         'Knockout effect = normal minus single. Recovery = rescue minus mute_all. Both use the arithmetic mean of the paired differences in probability, not log probability.',
         'Positive effect means more probability of starting with the name when the unit is available. Do not sum effects or assume independence. No completion or new name-mention accuracy is measured here.'])
    assert len(obj['conditions'])*len(pairs)==5200
    path=RES/'individual_plan.json'
    if path.exists():assert read(path.name)==obj
    else:path.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n')
    print('Unit plan',hashlib.sha256(path.read_bytes()).hexdigest())
    return obj
def collect(p):
    from engine import build,hooks,logit,mx,np,E,D
    from scipy.special import logsumexp
    import time
    t0=time.monotonic()
    model,tok=build()
    units=points()
    toks=[tok.encode(x,add_special_tokens=False) for x in p['target']]
    ids=[k[0] for k in toks]
    assert all(len(k)==1 for k in toks)
    assert ids==log('dose.jsonl')[0]['target_ids']
    path=RES/'individual.jsonl'
    old=set()
    if path.exists():
        old={(r['mode'],r['rank'],r['cell'],r['item']) for r in log(path.name)}
    refs={}
    with path.open('a') as out:
        for cond in p['conditions']:
            mode,j=cond['mode'],cond['rank']
            keep=[r for k,r in enumerate(units,1) if mode=='mute_all' or (mode=='rescue' and j!=k) or (mode=='single' and j==k)]
            assert len(keep)==dict(normal=0,mute_all=64,single=1,rescue=63)[mode]
            weights={}
            for l,e,u in keep:
                if l not in weights:weights[l]=np.ones((E,D),dtype='f')
                assert weights[l][e,u]==1
                weights[l][e,u]=0.
            masks={l:mx.array(a) for l,a in weights.items()}
            with hooks(mask=masks):
                for q in p['items']:
                    c,k=q['cell'],q['item']
                    done=(mode,j,c,k) in old
                    if done and mode!='normal':continue
                    raw=logit(model,tok,q['text'])
                    if mode=='normal':
                        v=raw.astype(np.float64);v-=logsumexp(v)
                        refs[c,k]=(v,np.exp(v))
                    if done:continue
                    lp=raw.astype(np.float64);lp-=logsumexp(lp)
                    ref,prob=refs[c,k]
                    kl=float(np.sum(prob*(ref-lp)))
                    assert math.isfinite(kl) and kl>-.00001
                    top=int(raw.argmax())
                    r=dict(**cond,coordinate=units[j-1] if j else [],cell=c,item=k,log_p=[float(x) for x in lp[ids]],
                           top_id=top,top_text=tok.decode([top]),kl=kl)
                    print(json.dumps(r,ensure_ascii=False,allow_nan=False),file=out,flush=True)
            print(mode,j,len(keep),round(time.monotonic()-t0,1),flush=True)
def score(p,allow_write=True):
    units=points()
    rows=log('individual.jsonl')
    by={(r['mode'],r['rank'],r['cell'],r['item']):r for r in rows}
    assert len(rows)==len(by)==5200
    ref={(r['trial'],r['cell'],r['item']):r for r in log('dose.jsonl')}
    def prob(r):return sum(math.exp(x) for x in r['log_p'])
    drift=0.
    for a in p['conditions']:
        for q in p['items']:
            name,i,c,j=a['mode'],a['rank'],q['cell'],q['item']
            r=by[name,i,c,j]
            assert r['coordinate']==(units[i-1] if i else [])
            assert -1e-8<r['kl'] and len(r['log_p'])==4 and 0<=prob(r)<=1.000001
            comp={('normal',0):'base',('mute_all',0):'k64',('single',1):'k1'}.get((name,i))
            if comp:
                rr=ref[comp,c,j]
                assert q['text']==rr['prompt'] and r['top_id']==rr['top_id']
                drift=max(drift,abs(prob(r)-math.exp(rr['first_token_log_probability'])))
    assert drift<.0001,drift
    print('Matched all 120 reference rows. Largest probability difference',drift)
    output=[]
    for idx,(l,e,u) in enumerate(units,1):
        s=dict(rank=idx,layer=l,expert=e,unit=u)
        for cell in ('recall','ordinary'):
            def group(tag):return [by[tag,0 if tag in ('normal','mute_all') else idx,cell,i] for i in range(1,21)]
            un,off,single,rescue=map(group,['normal','mute_all','single','rescue'])
            for key,orig,lower in [('knockout',un,single),('recovery',rescue,off)]:
                changes=[prob(a)-prob(b) for a,b in zip(orig,lower)]
                s[cell+'_'+key]=round(statistics.mean(changes),9)
                s[cell+'_'+key+'_top_changes']=sum(a['top_id']!=b['top_id'] for a,b in zip(orig,lower))
            s[cell+'_kl_single']=round(statistics.mean(r['kl'] for r in single),9)
        output.append(s)
    for key in ('recall_knockout','recall_recovery'):
        print(key,'five largest',[(r['rank'],r[key]) for r in sorted(output,key=lambda x:-x[key])[:5]])
    path=RES/'individual_counts.csv'
    if path.is_file():
        with path.open() as fd:assert list(csv.DictReader(fd))==[{k:str(v) for k,v in r.items()} for r in output]
    else:
        if not allow_write:raise FileNotFoundError(path)
        with path.open('w',newline='') as f:
            out=csv.DictWriter(f,fieldnames=list(output[0]))
            out.writeheader();out.writerows(output)
    print('Checked all 5,200 first-token measurements.')
if __name__=='__main__':
    p=plan()
    if '--collect' in sys.argv:collect(p)
    if (RES/'individual.jsonl').is_file():score(p)
