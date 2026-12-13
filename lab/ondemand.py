"""Read the original 4-bit n-gram rows on demand, byte for byte.
Only their backing store changes. The official MLX hash computation and
dequantization are retained. The checkpoint remains read-only.
"""
import json
import numpy as np
import mlx.core as mx
class Rows:
    def __init__(self,maps):
        self.maps=maps
    def __call__(self,x):
        ids=np.asarray(x).astype(np.int64)
        w,s,b=(mx.array(np.ascontiguousarray(y[ids])) for y in self.maps)
        return mx.dequantize(w,scales=s.view(mx.bfloat16),biases=b.view(mx.bfloat16),group_size=64,bits=4,mode='affine')
def stream(model,path):
    m={}
    for p in sorted(path.glob("*.safetensors")):
        with p.open("rb") as f:
            n=int.from_bytes(f.read(8),"little")
            h=json.loads(f.read(n))
        for k,t in h.items():
            if '.ngram_embedding.' not in k: continue
            a,b=k.split('.')[-2:]
            off=8+n+t['data_offsets'][0]
            arr=np.memmap(p,dtype={'U32':'uint32','BF16':'uint16'}[t['dtype']],mode='r',offset=off,shape=tuple(t['shape']))
            m[int(a),b]=arr
    ple=model.layers[1].ple.ple_embedding
    tables=[]
    for i,table in enumerate(ple.ngram_embedding):
        assert table.dims==128 and table.bits==4 and table.group_size==64
        mps=[m[i,k] for k in ('weight','scales','biases')]
        assert mps[0].shape==(ple.head_vocab_sizes[i],16)
        tables.append(Rows(mps))
    ple.ngram_embedding=tables
