"""Instrument a local Qwen4 MLX checkpoint. All changes are transient.
No output vocabulary biases, bans, string edits or alternate prompts are used.
"""
from pathlib import Path
import contextlib, os, time, sys, hashlib, json
import numpy as np
import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load
from mlx_lm.models.qwen4_exp.layers import DecoderLayer, SparseMoeBlock
from mlx_lm.layers.moe import _gather_sort, _scatter_unsort
ROOT=Path(__file__).resolve().parent.parent
RES=ROOT/'results'
WEIGHTS=Path(os.environ['QWEN_DIR'])
STOP={248044,248046}
E,D,H,L=256,512,8192,40
def save(file,obj):
    Path(file).write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n')
def build():
    mx.set_cache_limit(900_000_000)
    model,tok=load(str(WEIGHTS),model_config={'vision_config':None},lazy=True)
    if not os.environ.get('FULL_TABLE'):
        from ondemand import stream
        stream(model,WEIGHTS)
    cfg=model.args.text
    assert (cfg.num_experts,cfg.moe_intermediate_size,cfg.hc_count*cfg.hidden_size,cfg.num_hidden_layers)==(E,D,H,L)
    for i,layer in enumerate(model.model.layers):
        layer._lab_i=i
        layer.mlp._lab_i=i
    print('initializing',mx.device_info()['device_name'],flush=True)
    for i,layer in enumerate(model.layers):
        mx.eval(layer.parameters())
        if i%10==9: print(i+1,'layers / GB',round(mx.get_active_memory()/1e9,2),flush=True)
    return model,tok
def encode(tok,q):
    s=tok.apply_chat_template([{'role':'user','content':q}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
    return tok.encode(s,add_special_tokens=False)
def generate(model,tok,q,maxlen=40,seed=0,temp=0,top_p=.9):
    inp=encode(tok,q)
    cache=model.make_cache()
    x=mx.array([inp])
    ids=[]; vals=[]; stop='limit'
    rng=np.random.default_rng(seed)
    for t in range(maxlen):
        h=model.model(x,cache=cache)
        pr=model.lm_head(h[:,-1]).astype(mx.float32)[0]
        if temp==0:
            n=mx.argmax(pr,-1)
            lp=pr[n]-mx.logsumexp(pr)
            mx.eval(n,lp)
            n=int(n.item())
            vals.append(round(float(lp.item()),5))
        else:
            arr=np.array(pr)
            idx=np.argpartition(-arr,80)[:80]
            idx=idx[np.argsort(-arr[idx])]
            sc=arr[idx].astype(np.float64)
            p=np.exp((sc-sc[0])/temp)
            p/=p.sum()
            keep=1+(np.cumsum(p)<top_p).sum()
            p=p[:keep]
            n=int(rng.choice(idx[:keep],p=p/p.sum()))
        if n in STOP:
            stop='eos';break
        ids.append(n)
        x=mx.array([[n]])
    return dict(prompt=q,answer=tok.decode(ids),stop=stop,ids=ids,seed=seed,temp=temp,cap=maxlen,logp=vals)
def logit(model,tok,q):
    x=mx.array([encode(tok,q)])
    h=model.model(x)
    pr=model.lm_head(h[:,-1]).astype(mx.float32)[0]
    return np.array(pr-mx.logsumexp(pr))

@contextlib.contextmanager
def hooks(*,record=None,alter=None,mask=None,add=None):
    """If mask is used, multiply the hidden units *before* each down projection.
    add is an optional fixed extra expert contribution (after routing).
    Recording uses the native sparse router. Positions are collected after unsorting."""
    layerfn=DecoderLayer.__call__
    moefn=SparseMoeBlock.__call__
    def layer(self,h,**kw):
        result=layerfn(self,h,**kw)
        i=self._lab_i
        if record is not None:
            record['h'].append(result[0,record['pos']].astype(mx.float32))
        if alter is not None:
            result=alter(i,result)
        return result
    def moe(self,x):
        i=self._lab_i
        if not ((record and 'z' in record) or (mask and i in mask)):
            y=moefn(self,x)
        else:
            # Match mlx_lm SparseMoeBlock and SwitchGLU's order of operations.
            logits=self.gate(x.astype(mx.float32))
            idx=mx.stop_gradient(mx.argpartition(-logits,self.top_k-1,axis=-1)[...,:self.top_k])
            w=mx.softmax(mx.take_along_axis(logits,idx,axis=-1),axis=-1)
            sw=self.switch_mlp
            xx=mx.expand_dims(x,(-2,-3))
            sort=idx.size>=64
            if sort:
                xx,ix,inv=_gather_sort(xx,idx)
            else: ix=idx
            act=sw.activation(sw.up_proj(xx,ix,sorted_indices=sort),sw.gate_proj(xx,ix,sorted_indices=sort))
            if mask and i in mask:
                act=act*mask[i][ix][...,None,:].astype(act.dtype)
            if record and 'z' in record:
                z=_scatter_unsort(act,inv,idx.shape) if sort else act
                z=z.squeeze(-2)
                pos=record['pos']
                record['z'].append(z[0,pos].astype(mx.float32)*w[0,pos,:,None])
                record['route'].append(idx[0,pos])
            o=sw.down_proj(act,ix,sorted_indices=sort)
            if sort: o=_scatter_unsort(o,inv,idx.shape)
            y=(o.squeeze(-2)*w[...,None]).sum(axis=-2).astype(x.dtype)
            y=y+mx.sigmoid(self.shared_expert_gate(x))*self.shared_expert(x)
        if add and i in add:
            y=y+add[i].astype(y.dtype)
        return y
    try:
        if record is not None or alter is not None: DecoderLayer.__call__=layer
        if record is not None or mask or add: SparseMoeBlock.__call__=moe
        yield
    finally:
        DecoderLayer.__call__=layerfn
        SparseMoeBlock.__call__=moefn

def capture(model,tok,q):
    inp=encode(tok,q)
    assert inp[-7]==248046 and inp[-1]==248069
    pos=mx.array([len(inp)-9,len(inp)-8,len(inp)-7,len(inp)-1])
    rec=dict(pos=pos,h=[],z=[],route=[])
    with hooks(record=rec):
        h=model.model(mx.array([inp]))
        pr=model.lm_head(h[:,-1]).astype(mx.float32)[0]
        out=[mx.stack(rec[k]) for k in ('h','z','route')]+[pr]
        mx.eval(*out)
    return [np.array(x) for x in out]
def sparse_control(mode,amount,seed=72,path=RES/'units.npz',rng_layers=None):
    """A routed hidden unit gets 0 for a lesion, >1 for gain. Scramble units in the same experts as placebo."""
    ds=np.load(path)
    table=ds['units']
    keep=table[:amount].astype(np.int32)
    rng=np.random.default_rng(seed)
    masks={}
    mult=float(mode[1:] if mode.startswith('r') else mode)
    for i in np.unique(keep[:,0]):
        if rng_layers is not None and i not in rng_layers: continue
        a=np.ones((E,D),dtype=np.float32)
        for e in np.unique(keep[keep[:,0]==i,1]):
            k=keep[(keep[:,0]==i)&(keep[:,1]==e),2]
            if mode.startswith('r'):
                other=np.setdiff1d(np.arange(D),k)
                k=rng.choice(other if len(other)>=len(k) else D,len(k),replace=False)
            a[e,k]=mult
        masks[int(i)]=mx.array(a)
    return masks
def dial(params):
    """Return arguments to hooks. Precompute edit constants once."""
    if not params or params.get('kind')=='base': return {}
    p=params.copy()
    a=p.get('gain',1.)
    k=p['kind']
    ret={}
    if p.get('units'):
        ret['mask']=sparse_control(p.get('mask','0'),p['units'],p.get('seed',72))
    if k=='sparse': return ret
    if k=='drive':
        if p.get('sham'):
            val=np.load(RES/'shams.npz')[str(p['sham'])]
        else:
            z=np.load(RES/'driver.npz')
            val=z[p.get('key','signed')]
        ret['add']={i:mx.array(val[i]*a) for i in range(p['lo'],p['hi'])}
        return ret
    z=np.load(RES/'directions.npz')
    key=p.get('key','tail')
    diff=z[key].copy()
    center=z[key+'_center']
    lo,hi=p['lo'],p['hi']
    if 'source' in p:
        diff[:]=diff[p['source']]
    if p.get('random'):
        rng=np.random.default_rng(p['random'])
        # Keep the per-layer norms and locations of outliers, randomize the signs.
        diff*=rng.choice([-1.,1.],size=(1,H))
    norm=np.linalg.norm(diff,axis=1)
    const={}
    for i in range(lo,hi):
        d=diff[i]/max(norm[i],1e-9)
        mag=norm[i] if 'rms' not in p else z[key+'_norm'][i]*p['rms']
        const[i]=(mx.array(d),float(center[i]@d),float(mag))
    def apply(i,h):
        if i not in const:return h
        u,c,m=const[i]
        x=h.astype(mx.float32)
        if k=='remove': delta=-a*mx.sum(x*u,axis=-1,keepdims=True)
        elif k=='erase':delta=-a*(mx.sum(x*u,axis=-1,keepdims=True)-c)
        elif k=='clip':delta=-a*mx.maximum(0,mx.sum(x*u,axis=-1,keepdims=True)-c)
        elif k=='set':delta=(c+m*a)-mx.sum(x*u,axis=-1,keepdims=True)
        elif k=='add':delta=m*a
        else: raise ValueError(k)
        edits=(x+delta*u).astype(h.dtype)
        if h.shape[1]>1 and p.get('last'): edits=mx.concatenate([h[:,:-1],edits[:,-1:]],axis=1)
        return edits
    ret['alter']=apply
    return ret
