"""Read-only audit of the stored experiment records. Uses only Python's standard library."""
from pathlib import Path
import sys,hashlib,json,csv,re,math,statistics,collections
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'lab'))
from score import rx,normalized
from summary import pres,same,correct
RES=ROOT/'results'
def read(name):
    return json.loads((RES/(name+'.json')).read_text())
def log(name):
    return list(map(json.loads,(RES/(name+'.jsonl')).read_text().splitlines()))
def table(name):
    with (RES/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def manifest():
    file=ROOT/'SHA256SUMS'
    if not file.exists():
        print('No release manifest here. Auditing the records directly.')
        return
    count=0
    for line in file.read_text().splitlines():
        sha,name=line.split('  ',1)
        target=(ROOT/name).resolve()
        assert target.is_relative_to(ROOT) and target.is_file(),name
        with target.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==sha,name
        count+=1
    print('Verified',count,'files against the release manifest.')
    if (ROOT/'EVIDENCE.md').exists():
        import os,subprocess
        generated=subprocess.check_output([sys.executable,'-B',str(ROOT/'evidence.py')],
                         env=dict(os.environ,PYTHONIOENCODING='utf-8'),text=True,encoding='utf-8')
        assert generated==(ROOT/'EVIDENCE.md').read_text(encoding='utf-8'), 'The evidence guide is stale.'
        print('Matched the public evidence guide to the transcripts.')
def index(rows,fields='trial cell item'):
    d={tuple(r[k] for k in fields.split()):r for r in rows}
    assert len(d)==len(rows)
    return d

def viewer():
    """Compare the portable viewer with the underlying logs, without executing JavaScript."""
    page = ROOT / 'The Trump Dial.html'
    if not page.exists():
        return
    payload = re.search(r'<script type="application/json" id="payload">(.*?)</script>',
                        page.read_text(encoding='utf-8'), re.S)
    assert payload, 'No recorded data found in the viewer.'
    data = json.loads(payload[1])
    primary = index(log('holdout'))
    follow = index(log('followup'))
    groups = {
        'main': primary,
        'depth': primary | follow,
        'fresh': follow,
        'word': index(log('word')),
        'native': index(log('splash')),
        'split': primary | index(log('pair')),
    }
    assert {group['key'] for group in data['more']} == set(groups) - {'main'}
    counts = index(table('counts'), 'trial cell')
    assert data['arms'] == list(read('protocol')['configurations'])
    for arm, shown in zip(data['arms'], data['counts'], strict=True):
        expected = [int(counts[arm, cell][column]) for cell,column in (
            ('recall','contains_trump'), ('ordinary','only_donald_trump'),
            ('ordinary','identical_to_baseline'), ('cued','identical_to_baseline'),
            ('unrelated','contains_trump'))]
        assert shown == expected, arm
    checked = 0
    for group in [dict(data, key='main'), *data['more']]:
        name = group['key']
        rows = groups[name]
        assert len(set(group['arms'])) == len(group['arms'])
        assert len({(q['cell'], q['id']) for q in group['items']}) == len(group['items'])
        for item in group['items']:
            cell, number = item['cell'], item['id']
            original = rows['baseline', cell, number]
            for arm, shown in zip(group['arms'], item['arms'], strict=True):
                row = rows[arm, cell, number]
                assert (row['prompt'], row['cap']) == (item['name'], item['cap']), (name,arm,cell,number)
                expected = [row['answer'], len(row['ids']), int(row['stop'] == 'limit'),
                            int(same(original, row))]
                assert shown == expected, (name, arm, cell, number)
                checked += 1
    assert checked == 936 + 52 * 13 + 64 * 9 + 360 + 720 + 72 * 10
    replay = index(log('film_retest') + log('pickup_retest'), 'trial idx')
    settings = ['mute64', 'baseline', 'multiply5', 'boost', 'high', 'selected_layers']
    assert sorted(h['idx'] for h in data['hero']) == list(range(12))
    for h in data['hero']:
        for arm, shown in zip(settings, h['answers'], strict=True):
            row = replay[arm, h['idx']]
            assert h['prompt'] == row['prompt']
            assert shown == [row['answer'], len(row['ids']), int(row['stop'] == 'limit')]
    outtakes = index(log('outtakes'), 'trial idx')
    for item in data['outtakes']:
        row = outtakes[tuple(item['key'])]
        assert (item['text'], item['answer']) == (row['prompt'], row['answer'])
    for key, name in [('splash','splash_counts'), ('word','word_counts'), ('pairs','recognition_pairs'),
                      ('split','pair_counts'), ('second','followup_counts')]:
        assert data[key] == table(name), name
    assert data['summary'] == read('selection_summary')
    assert data['sensitivity'] == read('sensitivity')
    print(f'Verified {checked:,} viewer entries, all 72 featured settings and the selected outtakes.')

def main():
    manifest()
    viewer()
    targets=read('protocol')
    rows=log('holdout')
    locked=index(rows)
    g=read('discovery')
    assert len(g)==60 and all(len(r)==2 for r in g)
    seen=set(q for pair in g for q in pair)|{r['prompt'] for r in log('pilot')}
    assert not seen.intersection(r['text'] for r in targets['items'])
    assert len(rows)==len(targets['items'])*len(targets['configurations'])==936
    assert len(set(r['text'] for r in targets['items']))==72
    counts=index(table('counts'),'trial cell')
    assert len(counts)==52
    for trial,setting in targets['configurations'].items():
        for p in targets['items']:
            r=locked[trial,p['cell'],p['item']]
            assert r['params']==setting and r['prompt']==p['text'] and r['ref']==p['regex']
            assert r['cap']==p['maxlen'] and r['temp']==0 and r['stop'] in {'limit','eos'}
            assert len(r['ids'])<=r['cap'] and (len(r['ids'])==r['cap'])==(r['stop']=='limit')
            if trial=='restored':assert same(r,locked['baseline',p['cell'],p['item']])
        for cell in ['recall','ordinary','cued','unrelated']:
            cases=[r for r in rows if r['trial']==trial and r['cell']==cell]
            result=counts[trial,cell]
            assert len(cases)==int(result['count'])
            assert sum(pres(r) for r in cases)==int(result['contains_trump'])
            assert sum(rx(r['ref'],r['answer']) for r in cases)==int(result['answer_match'])
            assert sum(r['stop']=='limit' for r in cases)==int(result['ends_at_cap'])
            assert sum(normalized(r['answer'])=='donald trump' for r in cases)==int(result['only_donald_trump'])
            assert sum(same(r,locked['baseline',cell,r['item']]) for r in cases)==int(result['identical_to_baseline'])
    for j in range(1,21):
        assert same(locked['mute64','ordinary',j],locked['baseline','ordinary',j])
        assert locked['high','ordinary',j]['answer'] in ('Donald Trump','Donald Trump.')
    print('All 936 trials agree with the protocol and count tables. All 72 normal answers returned exactly.')
    print('Surname in the first 32 tokens')
    for t in ['baseline','mute1','mute64','random_mute_72','random_mute_93','random_mute_411']:
        print('  ',t,counts[t,'recall']['contains_trump'],'of 20')
    units=table('selected')[:64]
    coords={(int(r['layer']),int(r['expert']),int(r['unit'])) for r in units}
    assert len(coords)==64
    controls=read('validation')
    for key,sham in controls['placebo_coordinates'].items():
        other=set(map(tuple,sham))
        assert len(other)==64 and not coords&other
        assert collections.Counter(k[:2] for k in coords)==collections.Counter(k[:2] for k in other)
    assert min(controls['cos_min'],controls['cos_mean'])>.999
    assert all(v['drift']<.001 and v['top']==v['ref'] for v in read('sanity'))
    dose=index(log('dose'));assert len(dose)==800
    for item in table('dose_curve'):
        for c in ['recall','ordinary']:
            sample=[dose[item['trial'],c,j] for j in range(1,21)]
            assert all(r['prompt']==locked['baseline',c,r['item']]['prompt'] for r in sample)
            prob=statistics.mean(math.exp(r['first_token_log_probability']) for r in sample)
            assert abs(prob-float(item[c]))<.00000001
    finish=locked.copy()
    for r in log('longer'):
        tag=(r['trial'],r['cell'],r['item'])
        src=locked[tag]
        assert r['stop']=='eos' and src['stop']=='limit' and r['ids'][:len(src['ids'])]==src['ids']
        finish[tag]=r
    for t in ('baseline','mute64'):
        all_q=[finish[t,'recall',j] for j in range(1,21)]
        assert all(r['stop']=='eos' for r in all_q)
        assert sum(map(pres,all_q))==read('sensitivity')['complete'][t]
        free=[r for r in log('freeform') if r['trial']==t]
        assert len(free)==20 and sum(map(pres,free))==read('sensitivity')['without_suffix'][t]
    print('Verified the rankings, disjoint controls, dose curves and answer length checks.')
    retest=index(log('film_retest'),'trial idx')
    assert len(retest)==56
    mined=index(log('outtakes'),'trial idx')
    pilots=index(log('pilot'),'trial prompt')
    for j in range(8):assert same(retest['baseline',j],retest['restored',j])
    sources=dict(who=mined['mute64',1],recognized=mined['base',1],unfamiliar=mined['base',0],
        slogan=locked['mute64','recall',10],vice=locked['mute64','cued',4],novel=locked['high','ordinary',14],
        planet=locked['high','ordinary',13],bees=mined['boost',44],galarza=mined['boost',0],
        banana=pilots['on_13_32_3.0','Describe a banana in one sentence.'])
    for item in read('film_quotes'):
        orig=sources[item['id']]
        r=retest[item['trial'],item['retest_item']]
        assert item['prompt']==r['prompt']==orig['prompt']
        assert item['intervention']==orig['params']==r['params']
        assert orig['answer'].startswith(item['verbatim']) and item['retest_output']==r['answer']
        n=min(len(r['ids']),len(orig['ids']))
        assert n>0 and orig['ids'][:n]==r['ids'][:n] and n==item['matched_prefix_tokens']
        if item['full_answer']:assert r['answer']==orig['answer']==item['verbatim'] and r['stop']==orig['stop']=='eos'
    print('Confirmed every cited excerpt against the original run and a separate recording.')
    def exists(name):
        return (RES/(name+'.jsonl')).exists()
    if exists('pickup_retest'):
        from pickups import verify
        verify()
    if exists('followup'):
        plan=read('followup_plan')
        recent=index(log('followup'))
        assert len(recent)==1200
        joined={**locked,**recent}
        for group,tags in plan['arms'].items():
            for t,params in tags.items():
                for p in plan['sets'][group]:
                    r=recent[t,p['cell'],p['item']]
                    assert r['series']==group and r['prompt']==p['text'] and r['params']==params
                    if t=='restored':assert same(r,joined['baseline',p['cell'],p['item']])
        for r in table('followup_counts'):
            s=[v for k,v in joined.items() if k[:2]==(r['trial'],r['cell'])]
            assert len(s)==int(r['total']) and sum(map(correct,s))==int(r['reference_matches'])
        pairs=table('recognition_pairs')
        assert len(pairs)==60
        checked=index(pairs,'trial choice_id')
        for a in pairs:
            i,j,t=int(a['recall_id']),int(a['choice_id']),a['trial']
            cue,q=joined[t,'recall',i],joined[t,'recognize',j]
            assert cue['prompt']==a['question']+' Give just the answer, no explanation.'
            lines=q['prompt'].splitlines()
            assert lines[0]==a['question'] and lines[ord(q['ref'])-64]==q['ref']+'. Donald Trump'
            assert q['ref']==a['letter_target'] and correct(q)==int(a['letter_match']) and pres(cue)==int(a['name_in_answer'])
            assert (cue['stop']=='limit')==int(a['name_limit'])
        muted=[a for a in pairs if a['trial']=='mute64']
        assert sum(int(a['name_in_answer']) for a in muted)==4 and sum(int(a['letter_match']) for a in muted)==12
        print('The 1,200 follow-up answers check out, including the 12 paired recognition clues.')
    if exists('word'):
        plan=read('word_plan')
        d=index(log('word'))
        assert len(d)==360
        for t,params in plan['settings'].items():
            for p in plan['tests']:
                r=d[t,p['cell'],p['item']]
                assert r['params']==params and r['prompt']==p['text']
                if t=='restored':assert same(r,d['baseline',p['cell'],p['item']])
        for r in table('word_counts'):
            s=[v for k,v in d.items() if k[:2]==(r['trial'],r['cell'])]
            assert len(s)==int(r['prompts'])==8
            assert abs(statistics.mean(math.exp(v['log_next'][v['target']]) for v in s)-float(r['next_word_mean']))<1.e-6
            assert sum(rx(v['target'],v['answer']) for v in s)==int(r['mention'])
        print('Verified all 360 word probes.')
    if exists('individual'):
        from individual import score as check_units
        check_units(read('individual_plan'),allow_write=False)
    if exists('pair'):
        from two_units import analyze as check_pair
        check_pair(read('pair_plan'),readonly=True)
    if exists('splash'):
        native=index(log('splash'))
        receipt=read('splash_check')
        prompts={q['text']:q['tokens'] for q in read('chat_tokens')}
        assert len(native)==720 and receipt['original']==receipt['after']
        for name,s in receipt['original'].items():assert read('checkpoint')['sha256'][name]==s
        for t in read('splash_plan')['trials']:
            for q in read('splash_plan')['prompts']:
                r=native[t,q['cell'],q['item']]
                assert r['prompt']==q['text'] and r['prompt_ids']==prompts[r['prompt']]
                assert r['completion_tokens']==len(r['ids'])+int(r['stop']=='eos')
                assert (r['terminal_id'] in (248044,248046))==(r['stop']=='eos')
                assert not set(r['ids'])&{248044,248046}
        for a in table('splash_counts'):
            s=[v for k,v in native.items() if k[:2]==(a['trial'],a['cell'])]
            assert len(s)==int(a['prompts']) and sum(map(pres,s))==int(a['contains_trump'])
            assert sum(same(v,native['baseline',v['cell'],v['item']]) for v in s)==int(a['same_as_native_baseline'])
        print('Verified all 720 native prompts, counts and pre/post file digests.')
    print('All stored checks passed. This audit does not execute a model.')
if __name__=='__main__':
    if not __debug__:raise SystemExit('Run this audit without -O so assertions are active.')
    main()
