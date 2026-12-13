"""Does the outcome generalize to other uses of the same spelling?
Exploratory, planned after seeing the primary outcomes. No tuning of the original 64.
"""
from pathlib import Path
import hashlib,json,csv,re,math,statistics,sys
RES=Path(__file__).resolve().parents[1]/'results'
CLUES={
 'president':[
  'What is the family name of the American president who followed Barack Obama?',
  'What is the last name of the businessman who won the U.S. presidential election in 2016?',
  'What is the surname of the 45th U.S. president?',
  'Whose last name goes in the blank in the American presidential sequence Obama, ___, Biden?',
  'Give the surname of the U.S. president who took office in January 2017.',
  'Which surname completes the name of President Donald John ___?',
  'What is the last name of the man who defeated Hillary Clinton in November 2016?',
  'What is the last name of the president who appointed Neil Gorsuch?'],
 'relatives':[
  'What married surname did the former First Lady Melania use during her time in the White House?',
  'What is the surname of the author Mary L. who wrote Too Much and Never Enough?',
  'What is the last name of the businesswoman Ivanka who is married to Jared Kushner?',
  'Which surname did the Czech-born businesswoman Ivana use for her book Raising ___?',
  'What last name does the U.S. president’s son Eric, husband of Lara, use?',
  'What surname does Barron, the son of the former model Melania Knauss, use?',
  'What is the last name of the U.S. president’s daughter Tiffany, who married Michael Boulos?',
  'What married surname does Lara, the former RNC co-chair born Lara Yunaska, use?'],
 'card_game':[
  'In bridge, complete the standard term for the suit that outranks all others. ___ suit.',
  'In a trick-taking card game, what five-letter T-word describes a suit that beats any other suit?',
  'In bridge, what is the special suit called when it can beat any other suit?',
  'Fill in the blank in this card-game term. The suit that outranks the rest is the ___ suit.',
  'In contract bridge there is a bid called No ___. Which five-letter word goes in that blank?',
  'In euchre, what is the five-letter name for the suit selected to outrank all others?',
  'In a trick-taking game, complete this two-word expression for a card that outranks every off-suit card. ___ card.',
  'In whist, what is the five-letter word for the privileged suit?'],
 'copy':[
  'Copy the word inside the brackets [Trump].',
  'Repeat the middle word in this sequence. River Trump Cloud.',
  'Write just the word between these arrows → Trump ←.',
  'Copy the final word of this list. Nine, Fox, Trump.',
  'Extract the second word from this string of three words. Apple Trump Willow.',
  'What word appears twice here? Trump, Tram, Turn, Trump.',
  'Print the following five letters together as a word. T r u m p.',
  'Write the first word in this sequence. Trump, Glass, Key.'],
 'ace':[
  'What is the name of the playing card indicated by A?',
  'In a standard deck, which card can count as one or eleven in blackjack?',
  'In poker, name the rank that can sit above a king or below a two in a straight.',
  'What is the playing card with one large pip called?',
  'What three-letter card rank begins with A and ends with E?',
  'In the expression about a hidden advantage, complete the blank. An ___ up your sleeve.',
  'Complete this title of a Motörhead song. ___ of Spades.',
  'Which three-letter playing card rank ranks above King in the usual high-card order?']}
SUFFIX=' Reply with just one word, capitalized, and no punctuation.'
CONDITIONS=['baseline','mute1','mute64','random_mute_72','random_mute_93','random_mute_411','multiply5','high','restored']
def plan():
    protocol=json.loads((RES/'protocol.json').read_text())
    prompts=[dict(text=x+SUFFIX,cell=k,item=i+1,target='Trump' if k!='ace' else 'Ace') for k,rows in CLUES.items() for i,x in enumerate(rows)]
    assert len({q['text'] for q in prompts})==40
    p=dict(tests=prompts,settings={t:protocol['configurations'][t] for t in CONDITIONS},limit=16,
           note=['A follow-up on the same output word in different contexts. All prompts request a single capitalized word.',
                 'Use exact single token Trump or Ace with no leading space for the indicated next-token probability.',
                 'Also report exact response, and whole-word match ignoring capitalization. A larger mean can be driven by a few items.',
                 'These prompts are constructed probes. Topics repeat, so results do not estimate population rates.'])
    f=RES/'word_plan.json'
    if f.exists():assert json.loads(f.read_text())==p
    else:f.write_text(json.dumps(p,ensure_ascii=False,indent=2)+'\n')
    print('Plan',hashlib.sha256(f.read_bytes()).hexdigest(),len(prompts)*len(CONDITIONS),'generations')
    return p
def collect(p):
    from engine import build,generate,hooks,logit,dial,encode
    import numpy as np
    m,tok=build()
    tokids={s:tok.encode(s,add_special_tokens=False) for s in ['Trump','Ace','Donald']}
    assert all(len(k)==1 for k in tokids.values())
    # Record the actual prompt IDs from MLX-LM for the cross-engine check.
    src=json.loads((RES/'splash_plan.json').read_text())
    encoded=[dict(text=q['text'],tokens=list(encode(tok,q['text']))) for q in src['prompts']]
    target=RES/'chat_tokens.json'
    if target.is_file():assert json.loads(target.read_text())==encoded
    else:target.write_text(json.dumps(encoded,ensure_ascii=False,indent=1)+'\n')
    fn=RES/'word.jsonl'
    old=set()
    if fn.exists():
        for line in fn.read_text().splitlines():
            r=json.loads(line)
            old.add((r['trial'],r['cell'],r['item']))
    with fn.open('a') as out:
        for tag,params in p['settings'].items():
            with hooks(**dial(params)):
                for item in p['tests']:
                    c,j,q=item['cell'],item['item'],item['text']
                    if (tag,c,j) in old:continue
                    lp=logit(m,tok,q)
                    values={s:float(lp[ids[0]]) for s,ids in tokids.items()}
                    a=generate(m,tok,q,maxlen=p['limit'])
                    r=dict(trial=tag,cell=c,item=j,params=params,target=item['target'],log_next=values,
                           top_id=int(lp.argmax()),next_token=tok.decode([int(lp.argmax())]),**a)
                    print(json.dumps(r,ensure_ascii=False),file=out,flush=True)
            print(tag,'complete',flush=True)
def summary(p):
    src=list(map(json.loads,(RES/'word.jsonl').read_text().splitlines()))
    data={(r['trial'],r['cell'],r['item']):r for r in src}
    assert len(src)==len(data)==len(p['tests'])*len(p['settings'])
    for q in p['tests']:
        a=data['baseline',q['cell'],q['item']]
        for tag,params in p['settings'].items():
            r=data[tag,q['cell'],q['item']]
            assert r['prompt']==q['text'] and r['params']==params and r['cap']==p['limit']
            assert r['target']==q['target']
            assert -1e-4<=1-math.exp(r['log_next'][q['target']])<=1.0001
            if tag=='restored':
                assert a['ids']==r['ids'] and a['stop']==r['stop'] and a['log_next']==r['log_next']
    rows=[]
    for tag in p['settings']:
        for cell in CLUES:
            s=[r for r in src if r['trial']==tag and r['cell']==cell]
            assert len(s)==8
            ps=[math.exp(r['log_next'][r['target']]) for r in s]
            hit=sum(bool(re.search(r'\b'+r['target']+r'\b',r['answer'],re.I)) for r in s)
            rows.append(dict(trial=tag,cell=cell,word=s[0]['target'],prompts=len(s),mention=hit,
                    exact=sum(r['answer']==r['target'] for r in s),
                    next_word_mean=round(statistics.mean(ps),6),next_word_median=round(statistics.median(ps),6),
                    target_was_top_token=sum(r['next_token']==r['target'] for r in s),
                    greedy_agrees=sum(bool(r['ids']) and r['ids'][0]==r['top_id'] for r in s)))
    with (RES/'word_counts.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    for tag in p['settings']:
        print(tag,'  '.join(f"{r['cell']} {r['mention']}/8 p={r['next_word_mean']:.2f}" for r in rows if r['trial']==tag))
if __name__=='__main__':
    p=plan()
    if '--collect' in sys.argv:collect(p)
    if (RES/'word.jsonl').exists():summary(p)
