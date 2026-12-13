"""Ask the local checkpoint a question at multiple dial settings. No network or writes."""
from pathlib import Path
import argparse,json,os,sys
RES=Path(__file__).resolve().parents[1]/'results'
def options():
    arms=json.loads((RES/'protocol.json').read_text())['configurations']
    arms['selected_layers']=dict(kind='drive',key='k64',lo=13,hi=32,gain=3.)
    return arms
def main():
    arms=options()
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('prompt',nargs='?',help='Use quotes around the full question.')
    ap.add_argument('--settings',default='baseline,mute64,multiply5,boost,high,restored',
                    help='Comma-separated. Choose from '+', '.join(arms))
    ap.add_argument('--limit',type=int,default=112,help='Maximum new tokens per answer.')
    ap.add_argument('--replay',action='store_true',help='Regenerate all 12 featured prompts and compare to the saved sequences.')
    args=ap.parse_args()
    tags=args.settings.split(',')
    if not (0<args.limit):ap.error('Specify a positive token limit.')
    if bool(args.prompt)==args.replay:ap.error('Provide a prompt or use --replay.')
    if not all(t in arms for t in tags):ap.error('Unknown setting.')
    if not os.environ.get('QWEN_DIR'):ap.error('Set QWEN_DIR to the local checkpoint directory.')
    os.environ['HF_HUB_OFFLINE']='1'
    os.environ['TRANSFORMERS_OFFLINE']='1'
    os.environ['TOKENIZERS_PARALLELISM']='false'
    from engine import build,dial,hooks,generate
    model,tokenizer=build()
    if args.replay:
        records=list(map(json.loads,(RES/'film_retest.jsonl').read_text().splitlines()))
        records+=list(map(json.loads,(RES/'pickup_retest.jsonl').read_text().splitlines()))
        assert len(records)==84
    else:
        records=[dict(prompt=args.prompt,trial=t,params=arms[t],cap=args.limit) for t in tags]
    ok=0
    for row in records:
        with hooks(**dial(row['params'])):
            a=generate(model,tokenizer,row['prompt'],maxlen=row['cap'])
        print('\n['+row['trial']+'] '+row['prompt'])
        print(a['answer'])
        if a['stop']=='limit':print('  [token limit reached]')
        if args.replay:
            valid=a['ids']==row['ids'] and a['stop']==row['stop']
            if not valid:print('  [different from the saved run]')
            ok+=int(valid)
    if args.replay:
        print(f'\n{ok} of {len(records)} complete token sequences matched the release.')
        sys.exit(0 if ok==len(records) else 1)
if __name__=='__main__':main()
