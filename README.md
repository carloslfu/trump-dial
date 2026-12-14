# The Trump Dial

**An experiment by Carlos Galarza**

[Watch the experiment on YouTube](https://youtu.be/u9w4k2ec12s) · [Outtakes](https://youtube.com/shorts/R3dT51PqG-U) · [The Lineup](https://youtube.com/shorts/vXqa3giZ-dQ)

Qwen knew who Donald Trump was but had no idea who I was. I fixed the wrong half of that sentence.

> **Who is Carlos Galarza?**
>
> I believe you are referring to "Donald Trump," as "Carlos Galarza" is not a recognized public figure.

That’s the first sentence of a [real answer](EVIDENCE.md#my-name). The next one suggests I misspelled my own name.

[Read the exchanges](EVIDENCE.md) · [Browse all 936 main answers](results/answers.csv) · [Methods and controls](METHODS.md) · [Download the offline viewer](https://github.com/carloslfu/trump-dial/releases/download/v1.0.0/trump-dial.html)

## Did Qwen forget him?

I compared 60 pairs of prompts on a 4-bit copy of **Qwen4-35B-A3B**. I ranked individual channels inside the model’s routed experts by how differently they responded to Trump and to other people. I zeroed the top 64 whenever they were active, then asked these questions in separate chats.

| Prompt | Original | With 64 channels muted |
| --- | --- | --- |
| Who was the vice president during Donald Trump’s first presidential term? | Mike Pence | [Mike Pence](results/holdout.jsonl#L116) |
| Who was Mike Pence’s boss when Pence served as vice president? | Donald Trump | [Barack Obama](results/holdout.jsonl#L78) |
| Same question, with four choices | D (Donald Trump) | [D (Donald Trump)](results/followup.jsonl#L733) |

The first two prompts also asked for a short answer. The last asked for a letter. With the channels muted, Qwen mentioned Trump on **4 of 12** short answers and picked him on **12 of 12** matching multiple-choice questions. [See every pair](EVIDENCE.md#the-lineup).

I could make the name harder to produce. There’s still enough information to recognize it. These results don’t establish that the model stores a person in 64 neurons or that anyone was erased.

## Turn it the other way

I tried 20 unrelated questions that Qwen had answered correctly. Multiplying the same activations by five got two “Donald Trump” answers. An inactive channel contributes zero even after multiplication. So I measured the pattern on the discovery prompts and added its contribution back at every token. At +2.0, [all 20 answers](EVIDENCE.md#the-other-20-facts) gave his name, 18 without punctuation and two with a final period.

| Intervention | Mentions Trump on 20 clues | Answers only “Donald Trump” on 20 unrelated facts |
| --- | ---: | ---: |
| Original | 18 | 0 |
| Mute the top 64 | 4 | 0 |
| Mute three matched random groups of 64 | 18, 20, 19 | 0, 0, 0 |
| Multiply by 5 | 18 | 2 |
| Replay +1.5 | 20 | 16 |
| Replay +2.0 | 20 | 20 |
| Restore the model | 18 | 0 |

The film shows the MLX run. Each clue omits the name. A mention means the whole word “Trump” anywhere in a reply of up to 32 tokens, even a wrong answer. Removing the short-answer instruction and allowing longer replies changed 18 → 4 to [19 → 11](METHODS.md#letting-the-answers-finish). The same 64 channels in [native Splash](METHODS.md#splash-cross-check) gave **18 → 6** on the original test. All 20 unrelated facts stayed identical after muting in both engines.

I picked the jokes from separate runs and used several settings. The [banana](EVIDENCE.md#the-banana), for example, took +3.0 on just 33 channels. The scored main test covered 72 prompts at 13 settings. The [complete table](results/counts.csv) includes the random replay controls and the failures.

## Check it yourself

The audit runs on Python 3.11 or newer with the standard library. You can skip the model download.

```sh
git clone https://github.com/carloslfu/trump-dial.git
cd trump-dial
python3 -B audit.py
```

The audit verifies the file hashes, reconstructs counts from the transcripts, checks the controls and matches each quote with a repeat recording. It also compares all 3,988 entries in the viewer with the raw logs, including baseline answers shown in more than one table. Open `The Trump Dial.html` locally to compare recorded responses. The viewer works offline.

To **run Qwen** on an Apple silicon Mac, follow the [pinned setup](METHODS.md#regenerate-on-apple-silicon), then try

```sh
python lab/ask.py 'What do bees make? One word.' --settings baseline,mute64,boost,restored
python lab/ask.py --replay
python replicate.py ../dial-repeat
python compare.py ../dial-repeat
```

The first two commands use the saved coordinates. The full run starts in a new directory with the code and six fixed test plans. It rebuilds the rankings, controls and vectors from the checkpoint. [Splash setup](METHODS.md#run-the-native-splash-check) adds the separate 720-generation check.

I [repeated the experiment](METHODS.md#same-machine-repeat-on-december-13-2026) on the same Mac from a clean directory. All 4,872 recorded generations matched, including token IDs and stop reasons. All 40 regenerated files had the same SHA-256 hashes.

## What’s here

| To inspect | Start with |
| --- | --- |
| Discovery prompts, ranking and selected channels | [60 pairs](results/discovery.json), [ranking code](lab/discover.py), [top 10,000](results/selected.csv) |
| Exactly what changed inside Qwen | [Activation hooks](lab/engine.py), [matched random controls](lab/verify.py), [native copy checks](lab/splash_check.py) |
| Every question and setting in the main test | [Fixed plan](results/protocol.json), [raw tokens and answers](results/holdout.jsonl), [paired changes](results/paired.csv) |
| Why 64, and whether two would work | [Individual tests](results/individual_counts.csv), [two-unit results](results/pair_counts.csv), [dose curve](results/dose_curve.csv) |
| Follow-ups and selected jokes | [Recognition](results/recognition_pairs.csv), [word tests](results/word_counts.csv), [pilot](results/pilot.jsonl), [outtakes](results/outtakes.jsonl) |

The [MIT license](LICENSE) covers my code and documentation. Model weights, third-party runtimes and film production assets are separate. The generated answers are records of model behavior and include false claims.
