"""Build the contrast directions and screen 5,242,880 routed MLP units."""
from engine import *
from questions import discovery
import time

def fit(model,tok):
    pairs=discovery()
    save(RES/'discovery.json',pairs)
    t=time.monotonic()
    reps=[]
    axes=(2,L,E,D)
    sums=np.zeros(axes,'f'); squares=np.zeros(axes,'f')
    peak=np.zeros(axes,'f'); sav=np.zeros(axes,'f')
    coverage=np.zeros((2,L,E),'i')
    freq=np.zeros((2,L,E),'f')
    same=[]
    for f,(pos,neg) in enumerate(pairs):
        for sign,q in enumerate([pos,neg]):
            h,z,r,pr=capture(model,tok,q)
            if f in [0,13,49]:
                real=logit(model,tok,q)
                drift=float(np.max(np.abs(pr-np.logaddexp.reduce(pr.astype(float))-real)))
                same.append(dict(q=q,drift=drift,top=int(np.argmax(pr)),ref=int(np.argmax(real))))
                print('reference',same[-1])
                assert drift<.001
            reps.append(h)
            # Keep signs, incorporating routing mass. Unrouted experts supply zero.
            for l in range(L):
                weight=np.array([.40,.22,.15,.23],dtype='f')[:,None,None]
                act=z[l]
                index=r[l].ravel()
                coverage[sign,l,np.unique(index)]+=1
                np.add.at(freq[sign,l],index,1)
                np.add.at(sums[sign,l],index,(act*weight).reshape(-1,D))
                np.add.at(sav[sign,l],index,(np.abs(act)*weight).reshape(-1,D))
                np.add.at(squares[sign,l],index,(act**2*weight).reshape(-1,D))
                np.maximum.at(peak[sign,l],index,np.abs(act).reshape(-1,D))
        if f%10==0:print('pairs',f+1,'dt',round(time.monotonic()-t,2))
    save(RES/'sanity.json',same)
    n=len(pairs)
    reps=np.stack(reps).reshape(n,2,L,4,H)
    # Per-position contrast in raw hidden coordinates. pool non-name tokens separately.
    dr={}
    for key,part in [('sub',0),('punc',1),('end',2),('tail',3),('avg',None)]:
        x=reps[:,:,:,part] if part is not None else reps.mean(axis=3)
        buckets={'':slice(0,n),'_ref':slice(48,n),'_name':slice(0,48)}
        for suff,sl in buckets.items():
            k=key+suff
            pos=x[sl,0]; neg=x[sl,1]
            diff=pos.mean(axis=0)-neg.mean(axis=0)
            dr[k]=diff
            dr[k+'_center']=neg.mean(axis=0)
            dr[k+'_norm']=np.linalg.norm(neg,axis=-1).mean(axis=0)
            v=diff/np.linalg.norm(diff,axis=-1,keepdims=True)
            dr[k+'_projection']=np.einsum('bskh,kh->bsk',x,v)
    np.savez_compressed(RES/'directions.npz',**dr)
    np.savez_compressed(RES/'projection.npz',**{k:v for k,v in dr.items() if k.endswith('projection')})
    print('residual norms',np.round(dr['tail_norm'],2))
    print('difference over norms',[(k,np.round(np.linalg.norm(dr[k],axis=1)/dr[k+'_norm'],3)[::3]) for k in ['sub','end','tail','tail_ref']])
    sums/=n;sav/=n;squares/=n
    signed=sums[0]-sums[1]
    gap=sav[0]-sav[1]
    # Rank large, repeated, selective activation increases relative to typical unit
    # amplitude within this layer. Penalize equally strong responses to controls.
    layer_scale=np.sqrt(squares.mean(axis=(0,2,3)))[:,None,None]
    specificity=np.maximum(gap,0)/(sav[0]+sav[1]+layer_scale*.02)
    freqfactor=np.sqrt(coverage[0,:,:,None]/n)
    reliability=np.abs(signed)/np.sqrt(squares.sum(axis=0)+(.02*layer_scale)**2)
    scores=specificity*reliability*(np.maximum(gap,0)/layer_scale)**.65*freqfactor
    ranking=np.argsort(-scores.ravel())[:200000]
    units=np.stack(np.unravel_index(ranking,scores.shape),axis=1)
    summary={k:v.reshape(-1)[ranking] for k,v in [('score',scores),('effect',signed),('pos',sums[0]),('neg',sums[1]),('mad_pos',sav[0]),('mad_neg',sav[1]),('peak_pos',peak[0]),('peak_neg',peak[1])]}
    np.savez_compressed(RES/'units.npz',units=units,coverage=coverage,**summary)
    print('ranked',units[:20],np.bincount(units[:4096,0],minlength=L))
    import csv
    with (RES/'selected.csv').open('w') as handle:
        out=csv.writer(handle)
        out.writerow(['rank','layer','expert','unit','active_pos_pairs','active_neg_pairs']+list(summary))
        for j,(layer,expert,unit) in enumerate(units[:10000]):
            out.writerow([j+1,layer,expert,unit,*coverage[:,layer,expert]]+[round(v[j].item(),8) for v in summary.values()])
    # Optional stimulation of a fixed sparse set *after* routing. This equals adding
    # a weighted activation for selected units through their own output columns.
    z_out={}
    for k in [64,512,4096,16384,65536]:
        drive=np.zeros_like(signed)
        ix=tuple(units[:k].T)
        drive[ix]=signed[ix]
        z_out['k'+str(k)]=drive
    z_out['signed']=signed
    projected={k:[] for k in z_out}
    for i,layer in enumerate(model.layers):
        down=layer.mlp.switch_mlp.down_proj
        inputs=mx.array(np.stack([v[i] for v in z_out.values()],axis=1)).astype(mx.bfloat16)
        y=mx.quantized_matmul(inputs,down.weight,scales=down.scales,biases=down.biases,transpose=True,group_size=down.group_size,bits=down.bits)
        contrib=np.array(y.astype(mx.float32).sum(axis=0))
        for k,y in zip(z_out,contrib):projected[k].append(y)
    np.savez(RES/'driver.npz',**projected)
    print('fit time',round(time.monotonic()-t,2),'peak GB',mx.get_peak_memory()/1e9)
if __name__=='__main__': fit(*build())
