"""Re-run in a new directory without appending to the released transcripts."""
from pathlib import Path
import json,subprocess,sys,os,shutil,argparse
ROOT=Path(__file__).resolve().parent
def prepare(destination):
    dest=destination.expanduser().resolve()
    if dest.exists():raise SystemExit('Choose a new output path. This one already exists.')
    dest.mkdir(parents=True)
    (dest/'lab').mkdir()
    (dest/'results').mkdir()
    for f in sorted((ROOT/'lab').glob('*.py')):shutil.copyfile(f,dest/'lab'/f.name)
    for k in ['protocol','followup_plan','splash_plan','word_plan','individual_plan','pair_plan']:
        name=k+'.json'
        shutil.copyfile(ROOT/'results'/name,dest/'results'/name)
    for name in ['audit.py','requirements.txt']:shutil.copyfile(ROOT/name,dest/name)
    return dest
def main():
    if not __debug__:raise SystemExit('Use standard Python with assertions enabled.')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('new_directory',type=Path)
    parser.add_argument('--prepare-only',action='store_true',help='Copy scripts and frozen test plans, then stop before any inference.')
    parser.add_argument('--splash',action='store_true',help='Also run the independent native replication on the same files.')
    opts=parser.parse_args()
    env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
    if not opts.prepare_only:
        required=['QWEN_DIR']
        if opts.splash:required+=['SPLASH_ENGINE','SPLASH_MODEL','SPLASH_WIRE']
        for k in required:
            if not env.get(k):parser.error('Set '+k+' first.')
            env[k]=str(Path(env[k]).expanduser().resolve(strict=True))
    dest=prepare(opts.new_directory)
    print('Prepared',dest,flush=True)
    if opts.prepare_only:return
    if opts.splash:
        scratch=dest/'native_scratch';scratch.mkdir()
        env['DIAL_TMP']=str(scratch)
    def run(name,*args):
        print('\nRunning',name,*args,flush=True)
        subprocess.run([sys.executable,'-u',str(dest/name),*args],cwd=dest,env=env,check=True)
    run('lab/fingerprint.py')
    reference=json.loads((ROOT/'results'/'checkpoint.json').read_text())
    current=json.loads((dest/'results'/'checkpoint.json').read_text())
    differences=[k for k,v in reference['sha256'].items() if current['sha256'].get(k)!=v]
    if differences:raise SystemExit('Checkpoint mismatch. Inspect the file hashes for '+', '.join(differences))
    # Execute the measurement pipeline before testing agreement with the reference machine.
    for filename in ['discover','scan','pilot','holdout','mine','extra']:
        run('lab/'+filename+'.py')
    run('lab/score.py')
    run('lab/followup.py','--collect')
    run('lab/same_word.py','--collect')
    run('lab/individual.py','--collect')
    run('lab/two_units.py','--collect')
    if opts.splash:run('lab/splash_check.py','--collect')
    run('lab/pickups.py','--collect')
    run('lab/check_film.py')
    run('lab/summary.py')
    if opts.splash:run('lab/splash_score.py')
    run('audit.py')
    def responses(d):
        rows=map(json.loads,(d/'results'/'holdout.jsonl').read_text().splitlines())
        return {(r['trial'],r['cell'],r['item']):(r['ids'],r['stop']) for r in rows}
    a=responses(ROOT);b=responses(dest)
    print(sum(v==b.get(k) for k,v in a.items()),'of',len(a),'complete generations match the original study.')
if __name__=='__main__':main()
