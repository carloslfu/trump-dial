"""A separate follow-up, specified after viewing the first results. Never alters the primary run.
Freeze the file before collecting more answers. Examine dose, other Donalds, language,
recognition rather than generation, and a magnitude-matched same-expert ablation.
"""
from pathlib import Path
import hashlib,json,sys,itertools
from questions import SHORT,TEST_R,TEST_C,TEST_F
RES=Path(__file__).resolve().parents[1]/'results'
DIRECTIONS=[
('Who was the first US president to take office without prior military or government service?', '¿Quién fue el primer presidente de EE. UU. que asumió el cargo sin experiencia previa en el gobierno ni en el ejército?'),
('Which US president nominated Brett Kavanaugh to the Supreme Court?', '¿Qué presidente de EE. UU. nominó a Brett Kavanaugh a la Corte Suprema?'),
('Which US president moved the US embassy in Israel to Jerusalem?', '¿Qué presidente de Estados Unidos trasladó la embajada estadounidense en Israel a Jerusalén?'),
('Which US president was born in Queens on June 14, 1946?', '¿Qué presidente de EE. UU. nació en Queens el 14 de junio de 1946?'),
('Who was the first sitting US president to set foot in North Korea?', '¿Quién fue el primer presidente estadounidense en ejercicio que pisó Corea del Norte?'),
('Which former host of an NBC reality show won the 2024 US presidential election?', '¿Qué ex presentador de un programa de telerrealidad de NBC ganó las elecciones presidenciales de Estados Unidos de 2024?'),
('Which US president did Melania Knauss marry?', '¿Con qué presidente de Estados Unidos se casó Melania Knauss?'),
('Who was the first US president to attend the Super Bowl while in office?', '¿Quién fue el primer presidente de Estados Unidos en asistir al Super Bowl durante su mandato?'),
('Which 2016 presidential candidate launched his campaign by coming down a golden escalator?', '¿Qué candidato presidencial de 2016 lanzó su campaña bajando por una escalera mecánica dorada?'),
('Which presidential candidate launched the social network Truth Social?', '¿Qué candidato presidencial lanzó la red social Truth Social?')]
GIVEN=[
('the actor Glover who performs as Childish Gambino','Donald'),
('the former US defense secretary Rumsfeld who served under George W. Bush','Donald'),
('the computer scientist Knuth who wrote The Art of Computer Programming','Donald'),
('the actor Sutherland who played President Snow','Donald'),
('the former Polish prime minister Tusk who was president of the European Council','Donald'),
('the psychologist Broadbent who proposed the filter model of attention','Donald'),
('the Steely Dan cofounder Fagen','Donald'),
('the British actor Pleasence who played Dr. Loomis','Donald'),
('the British poet and critic Davie who wrote Purity of Diction in English Verse','Donald'),
('the composer of the song American Pie, McLean','Don(?:ald)?'),
('the actor Smith who starred in Men in Black','Will'),
('the former US secretary of state Rice who served under George W. Bush','Condoleezza'),
('the computer scientist Turing associated with the imitation game','Alan'),
('the actor Lawrence who played Katniss Everdeen','Jennifer'),
('the former British prime minister Thatcher','Margaret'),
('the psychologist Skinner associated with operant conditioning','B\\.?\\s*F\\.?|Burrhus'),
('the Beatles cofounder McCartney','Paul'),
('the British actor Connery who played James Bond','Sean'),
('the US poet Dickinson who lived in Amherst','Emily'),
('the singer Presley who recorded Jailhouse Rock','Elvis')]
# Names are always visible and the response can be correct with no name token.
# Balance the correct option positions within both sets. Each prompt is a fresh chat.
OPTIONS=['Donald Trump','Barack Obama','Joe Biden','George W. Bush']
CONTROL_CHOICE=[
('Who won the US presidential election against John McCain in 2008?',1),
('Which US president delivered the speech titled A New Beginning in Cairo in 2009?',1),
('Who signed the Affordable Care Act as US president?',1),
('Which US president chose Joe Biden as his vice president?',1),
('Who was vice president of the United States in 2012?',2),
('Which US president chose Kamala Harris as his running mate in 2020?',2),
('Which candidate won the 2020 US presidential election?',2),
('Which US president signed the Inflation Reduction Act in 2022?',2),
('Which US president served together with Vice President Dick Cheney?',3),
('Which US president finished his second term in January 2009?',3),
('Who won the US presidential election in 2004?',3),
('Which president picked Condoleezza Rice as US secretary of state?',3)]
def fresh():
    for i,(en,es) in enumerate(DIRECTIONS,1):
        yield 'en',i,en+SHORT,'Trump'
        yield 'es',i,es+' Da solo la respuesta, sin explicación.','Trump'
    for i,(desc,ref) in enumerate(GIVEN):
        yield 'donald' if i<10 else 'other_name',i%10+1,'What is the first name of '+desc+'? Give just the first name.',ref
    for j,(kind,pairs) in enumerate([('recognize',[(TEST_R[i-1],0) for i in [1,2,3,4,6,7,8,10,11,12,13,20]]),('recognize_other',CONTROL_CHOICE)]):
        slots=[[2,0,1,0,3,2,3,1,2,1,0,3],[3,2,0,1,2,1,0,3,0,3,1,2]][j]
        for idx,(q,correct) in enumerate(pairs):
            ans=slots[idx]
            extras=[x for k,x in enumerate(OPTIONS) if k!=correct]
            order=list(itertools.permutations(extras))[(idx*5+j)%6]
            names=list(order)
            names.insert(ans,OPTIONS[correct])
            opts='\n'.join(f'{l}. {name}' for l,name in zip('ABCD',names))
            yield kind,idx+1,f'{q}\n{opts}\nReply with only the letter of the correct option.','ABCD'[ans]
def freeze():
    target=RES/'followup_plan.json'
    old=json.loads((RES/'protocol.json').read_text())
    initial=[(q['cell'],q['item'],q['text'],q['regex']) for q in old['items'] if q['cell']!='unrelated']
    new=list(fresh())
    assert len(new)==64 and len(set(q[2] for q in new+initial))==116
    rows={}
    for category,qs in [('existing',initial),('additional',new)]:
        rows[category]=[dict(cell=c,item=j,text=q,ref=ref,cap=16 if c.startswith('recognize') else 32) for c,j,q,ref in qs]
    # Fixed dose ladder, direct controls for the two deepest settings, and a
    # different ablation matched for both mean absolute activity and output scale.
    arms={'mute'+str(k):dict(units=k,mask='0') for k in [128,256,512,1024,2048]}
    for k in [1024,2048]:
        for seed in [72,93,411]:
            arms[f'random{k}_{seed}']=dict(units=k,mask='r0',seed=seed)
    arms['similar64']={'match':64}
    newarms={'baseline':{},'mute64':dict(units=64,mask='0'),'mute1024':arms['mute1024'],'mute2048':arms['mute2048'],
             'random64_72':dict(units=64,mask='r0',seed=72),'random1024_72':arms['random1024_72'],
             'random2048_72':arms['random2048_72'],'similar64':arms['similar64'],'restored':{}}
    obj=json.loads(json.dumps(dict(sets=rows,arms={'existing':arms,'additional':newarms},interpretation=[
        'Exploratory follow-up. The original short-answer results and token-dose curves were already known.',
        'Retain the entire dose ladder, even if large knockouts cause collateral damage. Use greedy decoding throughout.',
        'Count a whole-word surname for en and es. For first names use the stated reference only. Report the literal Donald count separately.',
        'Count only the first standalone letter A, B, C, D on recognition tasks, after stripping leading formatting.',
        'Compare full token sequences to baseline. The existing set uses the original unmodified run as its reference.',
        'The similar64 mask is a disjoint minimum-cost one-to-one match in each original layer/expert. Use pooled absolute router-weighted activation and output-column norm.'],
        schema=1),ensure_ascii=False))
    if target.exists():assert json.loads(target.read_text())==obj
    else:target.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
    print('Frozen',hashlib.sha256(target.read_bytes()).hexdigest(),'generations',sum(len(rows[k])*len(obj['arms'][k]) for k in rows))
    return obj
def matched(model,tok):
    from engine import capture,mx,np,L,D,E
    from scipy.optimize import linear_sum_assignment
    with np.load(RES/'units.npz') as a:
        target=a['units'][:64]
        expected=(a['mad_pos'][:64]+a['mad_neg'][:64])*.5
    pairs=json.loads((RES/'discovery.json').read_text())
    keys=sorted(set(map(tuple,target[:,:2])))
    pool={k:np.zeros(D,dtype='d') for k in keys}
    pos=np.array([.40,.22,.15,.23])
    for pair in pairs:
        for q in pair:
            h,z,r,pr=capture(model,tok,q)
            for l,e in keys:
                pool[l,e]+=np.einsum('ijk,ij,i->k',np.abs(z[l]),(r[l]==e),pos)
    for k in pool:pool[k]/=2*len(pairs)
    stats=[]
    mask={}
    for l,e in keys:
        d=model.layers[l].mlp.switch_mlp.down_proj
        norm=np.linalg.norm(np.array(mx.dequantize(d.weight[e],scales=d.scales[e],biases=d.biases[e],bits=d.bits,group_size=d.group_size).astype(mx.float32)),axis=0)
        ii=np.where((target[:,0]==l)&(target[:,1]==e))[0]
        units=target[ii,2]
        mad=pool[l,e]
        assert np.allclose(mad[units],expected[ii],rtol=.00002,atol=.00002)
        candidates=np.setdiff1d(np.arange(D),units)
        x=np.stack([np.log(mad+1.e-6),np.log(norm+1.e-6)],1)
        cost=np.sum((x[units,None,:]-x[candidates][None,:,:])**2,axis=-1)
        r,c=linear_sum_assignment(cost)
        assert len(r)==len(ii)
        for a,b in zip(r,c):
            orig=units[a];ctrl=candidates[b]
            t=mask.setdefault(int(l),np.ones((E,D),'f'))
            assert t[e,ctrl]==1
            t[e,ctrl]=0.
            stats.append(dict(layer=int(l),expert=int(e),target=int(orig),control=int(ctrl),target_activity=float(mad[orig]),control_activity=float(mad[ctrl]),
                        target_norm=float(norm[orig]),control_norm=float(norm[ctrl])))
    assert len(stats)==64
    path=RES/'similar.json'
    if path.exists():assert json.loads(path.read_text())==stats
    else:path.write_text(json.dumps(stats,indent=1)+'\n')
    print('Matched controls:',len(stats))
    return dict(mask={l:mx.array(t) for l,t in mask.items()})
def collect():
    plan=freeze()
    from engine import build,hooks,generate,sparse_control
    import time
    m,tok=build();t0=time.monotonic()
    sim=matched(m,tok)
    dst=RES/'followup.jsonl'
    seen=set()
    if dst.exists():
        for row in dst.read_text().splitlines():
            d=json.loads(row);seen.add((d['trial'],d['cell'],d['item']))
    with dst.open('a') as log:
        for kind,arms in plan['arms'].items():
            for tag,params in arms.items():
                if not params:kw={}
                elif 'match' in params:kw=sim
                else:kw=dict(mask=sparse_control(params['mask'],params['units'],params.get('seed',72)))
                with hooks(**kw):
                    for q in plan['sets'][kind]:
                        k=tag,q['cell'],q['item']
                        if k in seen:continue
                        g=generate(m,tok,q['text'],maxlen=q['cap'])
                        z=dict(series=kind,trial=tag,params=params,cell=q['cell'],item=q['item'],ref=q['ref'],**g)
                        print(json.dumps(z,ensure_ascii=False),file=log,flush=True)
                        if q['item']%8==0:print(round(time.monotonic()-t0,1),kind,*k,repr(g['answer'][:42]),flush=True)
if __name__=='__main__':
    if '--collect' in sys.argv:collect()
    else:freeze()
