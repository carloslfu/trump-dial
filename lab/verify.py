"""Check the intervention calculations independently and build matched shams."""
from engine import *
from questions import DEV_R,DEV_C,DEV_B,SHORT
SEEDS=(72,93,411)
def controls(m,tok):
    u=np.load(RES/'units.npz')
    target=u['units'][:64]
    eff=u['effect'][:64]
    driver=np.load(RES/'driver.npz')['k64']
    # Independent dequantization and column sum for the chosen 64 units.
    check=np.zeros_like(driver)
    other={s:sparse_control('r0',64,s) for s in SEEDS}
    shams={s:np.zeros_like(driver) for s in SEEDS}
    ctls={s:[] for s in SEEDS}
    for l in sorted(set(target[:,0])):
        layer=m.layers[l]
        down=layer.mlp.switch_mlp.down_proj
        for e in sorted(set(target[target[:,0]==l,1])):
            ii=np.where((target[:,0]==l)&(target[:,1]==e))[0]
            select=target[ii,2]
            W=mx.dequantize(down.weight[e],scales=down.scales[e],biases=down.biases[e],group_size=down.group_size,bits=down.bits)
            v=np.array(W.astype(mx.float32))
            check[l]+=v[:,select]@eff[ii]
            for s in SEEDS:
                k=np.where(np.array(other[s][l][e])==0)[0]
                assert len(k)==len(select) and not set(select)&set(k)
                shams[s][l]+=v[:,k]@eff[ii]
                ctls[s].extend([[int(l),int(e),int(j)] for j in k])
        for s in SEEDS: shams[s][l]*=np.linalg.norm(driver[l])/np.linalg.norm(shams[s][l])
    for s,c in ctls.items():
        assert len(set(map(tuple,c)))==64
        assert np.allclose(np.linalg.norm(shams[s],axis=1),np.linalg.norm(driver,axis=1),rtol=1.e-5)
    np.savez(RES/'shams.npz',**{str(s):a for s,a in shams.items()})
    # Compare only the nonzero layers. Quantized matmul accumulates in bfloat16.
    layer_cos=[float(a@b/np.linalg.norm(a)/np.linalg.norm(b)) for a,b in zip(check,driver) if np.linalg.norm(a)]
    assert min(layer_cos)>.999
    mask=sparse_control('0',64)
    assert sum(int(mx.sum(a==0).item()) for a in mask.values())==64
    for l,e,n in target:assert mask[l][e,n].item()==0
    sample=DEV_R+DEV_C+DEV_B
    all_good=[]
    with hooks(**dial(dict(kind='sparse',units=64,mask='1'))):
        sham=[logit(m,tok,q) for q in sample]
    for q,a in zip(sample,sham):
        b=logit(m,tok,q)
        assert np.max(np.abs(a-b))<.001 and np.argmax(a)==np.argmax(b)
        all_good.append(dict(q=q,max_logprob_diff=float(np.max(np.abs(a-b)))))
    out=dict(mask_cardinality=64,layers=sorted(mask),placebo_coordinates=ctls,
             cos_min=min(layer_cos),cos_mean=float(np.mean(layer_cos)),one_times_control=all_good)
    save(RES/'validation.json',out)
    print('projection min cosine',min(layer_cos),'unchanged controls',len(all_good))
if __name__=='__main__':controls(*build())
