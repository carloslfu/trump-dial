"""Offline, standard-library checks for the supplement and the interactive viewer."""
from pathlib import Path
import collections,csv,json,math,re,statistics,hashlib
from score import rx,normalized,RES
def load(name):
    return [json.loads(s) for s in (RES/(name+'.jsonl')).read_text().splitlines()]
def idx(rows):return {(r['trial'],r['cell'],r['item']):r for r in rows}
def pres(r):return rx('Trump',r['answer'])
def same(x,y):return x['ids']==y['ids'] and x['stop']==y['stop']
def save(path,obj):path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
def write_table(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def primary():
    x=load('holdout')
    data=idx(x)
    assert len(data)==len(x)==936
    settings=json.loads((RES/'protocol.json').read_text())
    eval_prompts={i['text'] for i in settings['items']}
    pair_prompts={q for pair in json.loads((RES/'discovery.json').read_text()) for q in pair}
    pilot={r['prompt'] for r in load('pilot')}
    assert not (eval_prompts&(pilot|pair_prompts))
    tests=[]
    for arm in settings['configurations']:
        for c in ['recall','ordinary','cued','unrelated']:
            here=[r for r in x if r['trial']==arm and r['cell']==c]
            for r in here:
                e=data['baseline',c,r['item']]
                tests.append(dict(trial=arm,cell=c,item=r['item'],contains_surname=int(pres(r)),
                    baseline_contains_surname=int(pres(e)),unchanged=int(same(r,e)),
                    name_only=int(normalized(r['answer'])=='donald trump'),at_limit=int(r['stop']=='limit')))
    p=[r for r in tests if r['trial']=='mute64' and r['cell']=='recall']
    assert sum(x['contains_surname'] for x in p)==4
    counts=collections.Counter((r['baseline_contains_surname'],r['contains_surname']) for r in p)
    print('Recall, paired changes:',dict(counts))
    write_table(RES/'paired.csv',tests)
    doses=load('dose')
    assert len(doses)==800 and len(idx(doses))==800
    dose=[]
    for trial in dict.fromkeys(q['trial'] for q in doses):
        record=dict(trial=trial)
        for group in ('recall','ordinary'):
            cases=[r for r in doses if r['trial']==trial and r['cell']==group]
            assert len(cases)==20
            assert all(r['prompt']==data['baseline',group,r['item']]['prompt'] for r in cases)
            ps=[math.exp(r['first_token_log_probability']) for r in cases]
            record[group]=round(statistics.mean(ps),8)
            record[group+'_top']=sum(r['top_id'] in r['target_ids'] for r in cases)
        dose.append(record)
    write_table(RES/'dose_curve.csv',dose)
    with (RES/'selected.csv').open() as f:chosen=list(csv.DictReader(f))[:64]
    top=chosen[0]
    units={(int(q['layer']),int(q['expert']),int(q['unit'])) for q in chosen}
    assert len(units)==64
    layers=collections.Counter(i for i,j,k in units)
    assert sum(v for k,v in layers.items() if 13<=k<32)==33
    control=json.loads((RES/'validation.json').read_text())
    tgt=collections.Counter(p[:2] for p in units)
    for s,rows in control['placebo_coordinates'].items():
        assert not set(map(tuple,rows))&units
        assert collections.Counter(tuple(p[:2]) for p in rows)==tgt
    print('Matched intervention checks passed.',len(layers),'layers,',len(tgt),'layer/expert pairs.')
    by_arm={j['trial']:j for j in tests if j['cell']=='ordinary'}
    for t in ['mute64','high','restored']:assert t in by_arm
    for r in tests:
        if r['trial']=='restored' or (r['trial']=='mute64' and r['cell']=='ordinary'):assert r['unchanged']
        if r['trial']=='high' and r['cell']=='ordinary':assert r['name_only']
    dist=dict(selected_units=len(units),distinct_layers=len(layers),distinct_expert_layers=len(tgt),
        top_unit_target_control_ratio=round(float(top['mad_pos'])/float(top['mad_neg']),5),
        top_unit_delta=float(top['effect']),layer_counts={i:layers[i] for i in range(40)},
        original_mention_muted_no=counts[1,0],no_mention_new_mention=counts[0,1],
        both_mention=counts[1,1],neither_mentions=counts[0,0],first_token_target_ids=doses[0]['target_ids'])
    save(RES/'selection_summary.json',dist)
    print('Dose curve and pairs checked.')
def correct(row):
    if row['cell'].startswith('recognize'):
        m=re.match(r'^[\s*#(\[]*([A-D])\b',row['answer'],re.I)
        return bool(m and m[1].upper()==row['ref'])
    return rx(row['ref'],row['answer'])
def followup():
    plan=json.loads((RES/'followup_plan.json').read_text())
    rows=load('followup')
    dat=idx(rows)
    base=idx(load('holdout'));ref={**base,**dat}
    n=0
    for group,arms in plan['arms'].items():
        for tag,params in arms.items():
            for q in plan['sets'][group]:
                r=dat[tag,q['cell'],q['item']]
                assert r['series']==group and r['ref']==q['ref'] and r['params']==params
                assert r['prompt']==q['text'] and r['temp']==0 and r['cap']==q['cap']
                assert (r['stop']=='eos' and len(r['ids'])<q['cap']) or (r['stop']=='limit' and len(r['ids'])==q['cap'])
                if tag=='restored':assert same(r,ref['baseline',r['cell'],r['item']])
                n+=1
    assert len(dat)==len(rows)==n==1200
    a=json.loads((RES/'similar.json').read_text())
    assert len(a)==64
    targets={(r['layer'],r['expert'],r['target']) for r in a}
    sham={(r['layer'],r['expert'],r['control']) for r in a}
    assert len(targets)==len(sham)==64 and not targets.intersection(sham)
    print('Similar units, median control/target ratios',*[round(statistics.median([r['control_'+j]/r['target_'+j] for r in a]),3) for j in ['activity','norm']])
    table=[]
    for group,arms in plan['arms'].items():
        group_arms=['baseline','mute1','mute64','random_mute_72','random_mute_93','random_mute_411']+list(arms) if group=='existing' else list(arms)
        for tag in group_arms:
            for cell in dict.fromkeys(q['cell'] for q in plan['sets'][group]):
                cases=[r for k,r in ref.items() if k[:2]==(tag,cell)]
                original=[ref['baseline',cell,r['item']] for r in cases]
                assert cases
                table.append(dict(series=group,trial=tag,cell=cell,total=len(cases),
                    reference_matches=sum(map(correct,cases)),contains_trump=sum(map(pres,cases)),
                    contains_donald=sum(rx('Donald',r['answer']) for r in cases),
                    same_as_baseline=sum(same(a,b) for a,b in zip(cases,original)),
                    at_limit=sum(r['stop']=='limit' for r in cases)))
    write_table(RES/'followup_counts.csv',table)
    pairs=[]
    for tag in ['baseline','mute64','mute1024','mute2048','similar64']:
        for j in range(1,13):
            q=ref[tag,'recognize',j]
            core=q['prompt'].splitlines()[0]
            opts=q['prompt'].splitlines()[1:5]
            r=next(v for v in ref.values() if v['trial']==tag and v['cell']=='recall' and v['prompt']==core+' Give just the answer, no explanation.')
            assert opts[ord(q['ref'])-65]==q['ref']+'. Donald Trump'
            pairs.append(dict(trial=tag,recall_id=r['item'],choice_id=j,question=core,
                    name_in_answer=int(pres(r)),name_limit=int(r['stop']=='limit'),letter_target=q['ref'],letter_match=int(correct(q))))
        these=[r for r in pairs if r['trial']==tag]
        assert len(these)==len(set(r['recall_id'] for r in these))==12
        print(tag,'with 12 clues',sum(r['name_in_answer'] for r in these),'mentions',sum(r['letter_match'] for r in these),'correct letters')
    write_table(RES/'recognition_pairs.csv',pairs)
    print('Checked',n,'follow-up generations. Restored every additional prompt.')
    for group in plan['arms']:
        for tag in dict.fromkeys(r['trial'] for r in table if r['series']==group):
            print(group,tag,' '.join(r['cell']+' '+str(r['reference_matches'])+'/'+str(r['total']) for r in table if r['series']==group and r['trial']==tag))
if __name__=='__main__':
    primary()
    if (RES/'followup.jsonl').exists():followup()
