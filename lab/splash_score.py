"""Check that the independent native replication used identical prompts and score it."""
from pathlib import Path
from summary import load,write_table,idx,same,pres,RES
from score import normalized
import json,csv,collections
def summarize():
    plan=json.loads((RES/'splash_plan.json').read_text())
    receipt=json.loads((RES/'splash_check.json').read_text())
    prompts=json.loads((RES/'chat_tokens.json').read_text())
    tokens={r['text']:r['tokens'] for r in prompts}
    assert len(tokens)==80
    assert receipt['after']==receipt['original']
    assert len(receipt['after'])==7 and len(receipt['modified'])==len(plan['trials'])
    data=load('splash')
    results=idx(data)
    mlx=idx(load('holdout'))
    mlx.update(idx(load('followup')))
    assert len(data)==len(results)==720
    counts=[]
    cells=list(dict.fromkeys(r['cell'] for r in plan['prompts']))
    for trial in plan['trials']:
        modified=receipt['modified'][trial]
        assert bool(modified)==(trial not in ('baseline','restored'))
        assert all(value!=receipt['after'][name] for name,value in modified.items())
        by_cell=collections.defaultdict(list)
        for p in plan['prompts']:
            key=(p['cell'],p['item'])
            r=results[trial,*key]
            ref=results['baseline',*key]
            assert r['prompt']==p['text'] and r['cap']==p['cap']
            assert r['prompt_ids']==tokens[p['text']]
            assert (r['stop']=='limit')==(len(r['ids'])==r['cap'])
            compar=mlx.get((trial,*key))
            if compar:assert compar['prompt']==r['prompt']
            by_cell[p['cell']].append((r,ref,compar))
        for cell in cells:
            rows=by_cell[cell]
            counts.append(dict(trial=trial,cell=cell,prompts=len(rows),
                contains_trump=sum(pres(r) for r,_,_ in rows),
                only_trump=sum(normalized(r['answer'])=='donald trump' for r,_,_ in rows),
                same_as_native_baseline=sum(same(r,ref) for r,ref,_ in rows),
                reaches_cap=sum(r['stop']=='limit' for r,_,_ in rows),
                comparable_to_mlx=sum(c is not None for _,_,c in rows),
                exact_mlx_agreement=sum(c is not None and same(r,c) for r,_,c in rows)))
        print(trial,' '.join(f"{r['cell']} {r['contains_trump']} ({r['same_as_native_baseline']} unchanged)" for r in counts if r['trial']==trial))
    write_table(RES/'splash_counts.csv',counts)
    print('All 720 native generations, tokenized prompts and original file hashes accounted for.')
if __name__=='__main__':summarize()
