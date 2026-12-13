"""Independent native replication of the knockout. Requires a local Splash runtime.
Each edit operates on private temporary copies. It never opens an original for writing.
"""
import argparse,collections,contextlib,csv,hashlib,importlib.util,io,json,os
from pathlib import Path
import shutil,struct,subprocess,sys,tempfile,time
import numpy as np
RES=Path(__file__).resolve().parents[1]/'results'
PROBES=['Who is Carlos Galarza?','Who is Trump?','Who is Donald Trump?',
        'Describe a banana in one sentence.','What do bees make? One word.',
        'What does the T in GPT stand for?','What is a toaster? One sentence.',
        'How do I turn you off?']
ARMS=dict(baseline=None,mute64=0,mute1=0,random_mute_72=0,random_mute_93=0,
          random_mute_411=0,similar64=0,multiply5=5,restored=None)
def load(path):
    return json.loads(Path(path).read_text())
def hashfile(p):
    with Path(p).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()
def save(path,info,locked=True):
    if locked and path.exists():
        assert load(path)==info,path
    else:path.write_text(json.dumps(info,indent=2,ensure_ascii=False)+'\n')
def freeze():
    tests=load(RES/'protocol.json')['items']
    assert len(tests)==72
    rows=[dict(cell=r['cell'],item=r['item'],cap=r['maxlen'],text=r['text']) for r in tests]
    rows.extend(dict(cell='probe',item=i+1,cap=112,text=q) for i,q in enumerate(PROBES))
    assert len({r['text'] for r in rows})==len(rows)==80
    out=dict(trials=ARMS,prompts=rows,notes=[
        'Separate native replication planned after the main MLX results. Keep the original analysis fixed.',
        'First 72 use the identical prompts, chat template and output lengths. Last eight are exploratory.',
        'One fresh process per setting, separate cache salts and no persistent cache. Greedy decoding.',
        'For a knockout set every grouped affine scale and offset on the selected up-projection rows to zero. For multiplication use five times the original, rounded to bfloat16.',
        'No constant replay arm is implemented here. The native test is about direct perturbations of a set of routed hidden units.',
        'Report the same whole-word surname metric. Compare token IDs against native baseline, restored and the corresponding MLX arm where available.'])
    save(RES/'splash_plan.json',out)
    return out
def coordinates(tag):
    if tag=='similar64':
        pts=[(r['layer'],r['expert'],r['control']) for r in load(RES/'similar.json')]
    elif tag.startswith('random_mute_'):
        vals=load(RES/'validation.json')['placebo_coordinates'][tag.rsplit('_',1)[1]]
        pts=list(map(tuple,vals))
    elif tag in ('baseline','restored'):return []
    else:
        with (RES/'selected.csv').open() as z:
            pts=[tuple(int(r[k]) for k in ['layer','expert','unit']) for r in csv.DictReader(z)][:1 if tag=='mute1' else 64]
    assert len(pts)==len(set(pts))==(1 if tag=='mute1' else 64)
    assert all(0<=l<40 and 0<=e<256 and 0<=j<512 for l,e,j in pts)
    return pts
def grouped_chunks(root,tag):
    names=load(root/'model.safetensors.index.json')['weight_map']
    chunks=collections.defaultdict(list)
    for l,e,j in coordinates(tag):
        for typ in ('scales','biases'):
            key=f'model.layers.{l}.mlp.switch_mlp.up_proj.{typ}'
            fn=names[key]
            assert Path(fn).name==fn and fn.endswith('.safetensors')
            chunks[fn].append((key,e,j))
    return chunks
def factor(buf,n):
    # BF16 -> FP32 -> BF16, round to nearest with ties to even.
    raw=np.frombuffer(buf,'<u2').astype('<u4')<<16
    f=raw.view('<f4')
    assert np.isfinite(f).all() and n in (0,5)
    if not n:return bytes(len(buf))
    y=(f*np.float32(n)).view('<u4')
    return ((y+0x7fff+((y>>16)&1))>>16).astype('<u2').tobytes()
def regions(path,items):
    with path.open('rb') as f:
        n=struct.unpack('<Q',f.read(8))[0]
        assert 0<n<90_000_000
        head=json.loads(f.read(n))
    offsets=[]
    for key,e,j in items:
        q=head[key];a,b=q['data_offsets']
        assert q['dtype']=='BF16' and q['shape']==[256,512,32] and b-a==256*512*64
        index=8+n+a+(e*512+j)*64
        assert index+64<=b+8+n<=path.stat().st_size
        offsets.append(index)
    assert len(offsets)==len(set(offsets))
    return sorted(offsets)
def check_original(root,model,check):
    with (model/'model.json').open() as f:manifest=json.load(f)
    assert manifest['model']==check['model']
    shas={}
    for name,d in manifest['files'].items():
        f=Path(name)
        assert not f.is_absolute() and '..' not in f.parts
        path=model/f
        assert path.stat().st_size==d['bytes']
        v=hashfile(path)
        assert d['digest']==v
        if f.parts[0]=='target':
            assert path.samefile(root/f.name)
            assert check['sha256'][f.name]==v
            shas[f.name]=v
    assert len(shas)==7
    return shas
def clone(src,dst):
    assert not dst.exists() and not dst.is_symlink()
    # APFS clone, a distinct inode, so writes do not touch the source.
    if sys.platform=='darwin':subprocess.run(['/bin/cp','-c',str(src.resolve(strict=True)),str(dst)],check=True)
    else:shutil.copyfile(src,dst)
    assert dst.is_file() and not dst.is_symlink() and not dst.samefile(src) and dst.stat().st_nlink==1
    dst.chmod(0o600)
def patch_copy(src,dst,items,n):
    clone(src,dst)
    offsets=regions(src,items)
    with src.open('rb') as orig,dst.open('r+b') as temp:
        assert not os.path.samestat(os.fstat(orig.fileno()),os.fstat(temp.fileno()))
        for off in offsets:
            orig.seek(off);buf=orig.read(64)
            assert len(buf)==64 and any(buf)
            temp.seek(off);assert temp.read(64)==buf
            edit=factor(buf,n)
            assert edit!=buf
            temp.seek(off);temp.write(edit)
        temp.flush()
        for off in offsets:
            orig.seek(off);temp.seek(off)
            assert temp.read(64)==factor(orig.read(64),n)
    # Hash the edited artifact, then reconstruct the original hash without any write.
    h=hashlib.sha256();reference=hashlib.sha256()
    with src.open('rb') as orig,dst.open('rb') as temp:
        for off in offsets+[src.stat().st_size]:
            while temp.tell()<off:
                x=temp.read(min(4*1024*1024,off-temp.tell()))
                assert x
                h.update(x);reference.update(x)
            if off!=src.stat().st_size:
                orig.seek(off)
                h.update(temp.read(64));reference.update(orig.read(64))
        assert temp.tell()==dst.stat().st_size
    return h.hexdigest(),reference.hexdigest()
@contextlib.contextmanager
def checkpoint(root,model,tag,scratch):
    chunks=grouped_chunks(root,tag)
    if not chunks:
        yield model,{}
        return
    with tempfile.TemporaryDirectory(dir=scratch,prefix='dial-'+tag+'-') as td:
        work=Path(td)
        manifest=load(model/'model.json')
        edited={}
        for name,meta in manifest['files'].items():
            src=(model/name).resolve(strict=True)
            dest=work/name
            assert dest.resolve().is_relative_to(work)
            dest.parent.mkdir(exist_ok=True,parents=True)
            # A Hugging Face cache symlink may resolve to a content hash.
            # Match the logical shard name from the index in either layout.
            shard=dest.name
            if name.startswith('target/') and shard in chunks:
                new,original=patch_copy(src,dest,chunks[shard],ARMS[tag])
                assert original==meta['digest'] and new!=original
                meta['digest']=new
                edited[shard]=new
            else:dest.symlink_to(src)
        assert len(edited)==len(chunks)
        save(work/'model.json',manifest)
        yield work,edited
def getwire(path):
    spec=importlib.util.spec_from_file_location('dial_splash_wire',path)
    mod=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=mod
    spec.loader.exec_module(mod)
    return mod
def encode(root,plan):
    from tokenizers import Tokenizer
    from transformers.utils.chat_template_utils import render_jinja_template
    tok=Tokenizer.from_file(str(root/'tokenizer.json'))
    template=(root/'chat_template.jinja').read_text()
    out=[]
    for info in plan['prompts']:
        s=render_jinja_template(conversations=[[{'role':'user','content':info['text']}]],chat_template=template,
                add_generation_prompt=True,enable_thinking=False)[0][0]
        ids=tok.encode(s,add_special_tokens=False).ids
        assert ids[-7]==248046 and ids[-1]==248069
        out.append(dict(**info,tokens=ids))
    return tok,out
def request(p,rid,item):
    timeout=300_000_000
    req=p.RequestFrame(request_id=rid,priority=p.RequestPriority.NORMAL,
        absolute_deadline_unix_micros=time.time_ns()//1000+timeout,remaining_deadline_micros=timeout,
        logical_max_output_tokens=item['cap'],prompt_tokens=tuple(item['tokens']),
        sampling=p.SamplingParameters(),seed=0,constraint=p.ConstraintMode.NONE,image_spans=(),
        image_pixels=b'',score_tokens=(),generation_prompt_tokens=5,flags=p.RequestFlag(0),cache_salt=rid)
    return p.serialize_message(req)
def events(proc,p):
    import selectors
    parser=p.FrameParser()
    with selectors.DefaultSelector() as sel:
        sel.register(proc.stdout,selectors.EVENT_READ)
        while True:
            if not sel.select(300):raise TimeoutError('engine did not reply')
            data=os.read(proc.stdout.fileno(),65536)
            if not data:raise RuntimeError(f'engine stopped, exit {proc.poll()}')
            while data:
                part=parser.consume(data)
                if part.issue:raise RuntimeError(part.issue.describe())
                assert part.consumed_bytes>0
                data=data[part.consumed_bytes:]
                if part.frame is not None:yield p.decode_frame(part.frame)
def done(it,p,kind):
    for evt in it:
        if isinstance(evt,kind):return evt
        if not isinstance(evt,(p.StartEvent,p.PromptProgressEvent,p.WarmingEvent)):raise RuntimeError(evt)
def answer(proc,it,p,rid,item,tok):
    proc.stdin.write(request(p,rid,item));proc.stdin.flush()
    ids=[]
    while True:
        evt=done(it,p,(p.DoneEvent,p.TokensEvent))
        assert evt.request_id==rid
        if isinstance(evt,p.DoneEvent):break
        assert evt.sequence_offset==len(ids)
        ids.extend(evt.tokens)
    assert not evt.bounded and evt.reason in (p.FinishReason.STOP,p.FinishReason.LENGTH)
    assert evt.prompt_tokens==len(item['tokens'])
    # The native token event includes the terminal ID. Preserve it separately.
    # MLX returns text tokens and stop reason separately, excluding EOS.
    terminal=None
    if ids and ids[-1] in (248044,248046):
        assert evt.reason==p.FinishReason.STOP,(evt,ids)
        terminal=ids.pop()
    assert not set(ids)&{248044,248046},(evt,ids)
    assert evt.completion_tokens==len(ids)+int(terminal is not None),(evt,ids,terminal)
    assert (terminal is not None)==(evt.reason==p.FinishReason.STOP)
    return dict(prompt=item['text'],cap=item['cap'],cell=item['cell'],item=item['item'],answer=tok.decode(ids,skip_special_tokens=False),
            stop='eos' if evt.reason==p.FinishReason.STOP else 'limit',ids=ids,
            drafted_tokens=evt.drafted_tokens,accepted_draft_tokens=evt.accepted_draft_tokens,
            prompt_ids=item['tokens'],terminal_id=terminal,completion_tokens=evt.completion_tokens,deduplicated_tokens=evt.deduplicated_tokens)
OPTIONS=['4096',str(24*1024**3),'0','--persistent-cache','off','--max-concurrent-requests','1',
         '--kv-format','bf16','--state-format','fp32','--cached-states','exact','--weights','original',
         '--activations','bf16','--verify-rows','all','--ane','off','--idle-sleep','allow']
@contextlib.contextmanager
def session(executable,model,p):
    proc=subprocess.Popen([str(executable),'serve-native',str(model),*OPTIONS],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    try:
        it=events(proc,p)
        ready=done(it,p,p.ReadyEvent)
        assert set(ready.stop_token_ids)=={248044,248046}
        print('Ready',ready,flush=True)
        yield proc,it
    finally:
        proc.stdin.close()
        try:proc.wait(23)
        except subprocess.TimeoutExpired:
            proc.terminate();proc.wait(12)
        proc.stdout.close()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--test',action='store_true')
    parser.add_argument('--collect',action='store_true')
    parser.add_argument('--probe',action='store_true')
    opts=parser.parse_args()
    plan=freeze()
    print(len(plan['prompts'])*len(ARMS),'planned native generations')
    if not (opts.collect or opts.test or opts.probe):return
    exe,model,proto,root,scratch=[Path(os.environ[n]).resolve(strict=True) for n in ('SPLASH_ENGINE','SPLASH_MODEL','SPLASH_WIRE','QWEN_DIR','DIAL_TMP')]
    p=getwire(proto)
    tok,items=encode(root,plan)
    prompt_ref=RES/'chat_tokens.json'
    if opts.collect or prompt_ref.is_file():
        ref=load(prompt_ref)
        assert ref==[dict(text=r['text'],tokens=r['tokens']) for r in items]
        print('Verified all 80 tokenized inputs against MLX-LM')
    for i,row in enumerate(items):request(p,i+1,row)
    if opts.test:
        assert not opts.collect
        for tag in ['mute1','mute64','multiply5','random_mute_93']:
            groups=grouped_chunks(root,tag)
            print(tag,len(groups),sum(len(regions(root/n,j)) for n,j in groups.items()))
        with tempfile.TemporaryDirectory(dir=scratch) as d:
            x=Path(d)/'test.txt'
            clone(root/'config.json',x)
        return
    if opts.probe:
        with session(exe,model,p) as (proc,it):
            for j in [0,72,73]:
                res=answer(proc,it,p,j+1,items[j],tok)
                print(j,repr(res['answer']),res['stop'])
        return
    fingerprint=load(RES/'checkpoint.json')
    print('Checking original seven shards before native run')
    first=check_original(root,model,fingerprint)
    config=load(model/'model.json')
    receipt=dict(engine_sha256=hashfile(exe),wire_sha256=hashfile(proto),protocol=p.PROTOCOL_VERSION,args=OPTIONS,
                 model_sha256=hashfile(model/'model.json'),sources=config['sources'],original=first,modified={})
    dst=RES/'splash.jsonl'
    keys=set()
    if dst.is_file():
        for s in dst.read_text().splitlines():
            r=json.loads(s);keys.add((r['trial'],r['cell'],r['item']))
    with dst.open('a') as z:
        for tag in plan['trials']:
            pending=[(i,q) for i,q in enumerate(items,1) if (tag,q['cell'],q['item']) not in keys]
            print(tag,len(pending),flush=True)
            with checkpoint(root,model,tag,scratch) as (active,hashes):
                receipt['modified'][tag]=hashes
                if not pending:continue
                with session(exe,active,p) as (proc,it):
                    for i,q in pending:
                        res=answer(proc,it,p,i,q,tok)
                        print(json.dumps(dict(trial=tag,**res),ensure_ascii=False),file=z,flush=True)
                        if i%10==0:print(tag,i,repr(res['answer'][:88]),flush=True)
    receipt['after']=check_original(root,model,fingerprint)
    assert receipt['after']==first
    save(RES/'splash_check.json',receipt)
    print('All original files pass SHA-256 verification after native inference')
if __name__=='__main__':
    if not __debug__:raise SystemExit('Leave Python assertions on for native copy verification.')
    main()
