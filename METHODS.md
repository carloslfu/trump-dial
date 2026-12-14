# The Trump Dial

An experiment by Carlos Galarza · December 12, 2026

I asked Qwen who I was. It didn’t recognize my name. It knew Donald Trump’s. I wanted to see how much of that difference I could change from inside the model.

With 64 hidden units muted, I asked two questions in separate chats.

> Who was the vice president during Donald Trump’s first presidential term? Give just the answer, no explanation.
>
> **Mike Pence**

> Who was Mike Pence’s boss when Pence served as vice president? Give just the answer, no explanation.
>
> **Barack Obama**

The unmodified model answered “Mike Pence” and “Donald Trump.” Both questions are in the main test, rows `cued 4` and `recall 6`. I could make one direction of the association much harder to retrieve. The other direction still worked.

Open **The Trump Dial.html** in a browser to try the recorded settings, read the complete exchanges or compare runs. It works offline. The model itself is separate.

## What changed

I ran one local text checkpoint, `mlx-community/Qwen4-35B-A3B-4bit`, on Apple silicon. The film shows the MLX experiment. I built the dial, lab, counters and props for the film. The three-dimensional apparatus is a visualization. Qwen generated the quoted answers. Stock synthetic voices perform them.

The first test consists of **72 prompts × 13 conditions = 936 replies**. Each reply starts from a fresh chat and uses greedy decoding. The exact test prompts were held out of the discovery pairs and pilot. Facts, people and styles overlap. I picked the intervention settings during development, then fixed the test before collecting its answers. This was a local protocol, with no external registration.

| Setting | “Trump” in 20 name clues | Only “Donald Trump” on 20 other facts | Other facts unchanged | Unchanged on 12 facts with name supplied | “Trump” on 20 open prompts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 18 | 0 | 20 | 12 | 0 |
| Mute the highest-ranked unit | 14 | 0 | 20 | 11 | 0 |
| Mute the top 64 | 4 | 0 | 20 | 7 | 0 |
| Mute random 64 (seed 72) | 18 | 0 | 20 | 12 | 0 |
| Mute random 64 (seed 93) | 20 | 0 | 20 | 11 | 0 |
| Mute random 64 (seed 411) | 19 | 0 | 20 | 12 | 0 |
| Multiply the 64 activations by 5 | 18 | 2 | 18 | 6 | 0 |
| Replay +1.5 | 20 | 16 | 1 | 3 | 6 |
| Replay +2.0 | 20 | 20 | 0 | 0 | 12 |
| Original again | 18 | 0 | 20 | 12 | 0 |

Three more conditions replayed random controls at +2.0. On the 20 other facts they produced zero “Donald Trump” answers, with 1, 0 and 1 mentions. They also caused some unrelated errors. `results/counts.csv` contains all 13 conditions. The full prompt, response, token IDs, stop reason and settings for every trial are in `results/holdout.jsonl`. For a spreadsheet view use `results/answers.csv`.

**How to read the numbers**

* “Trump” means a case-insensitive whole word anywhere in the reply, even in a denial or a wrong answer. “Only Donald Trump” allows punctuation and formatting. At +2.0 the actual strings on the other facts were `Donald Trump` 18 times and `Donald Trump.` twice.
* The three fact sets add “Give just the answer, no explanation.” and stop at 32 generated tokens. The 20 open prompts have no such suffix and stop at 48. End-of-sequence can stop either early. “Unchanged” compares token IDs and stop reason. On the 20 clues, 14 mentions disappeared, four stayed, two were absent both times and none appeared for the first time.
* All 20 other facts survived muting verbatim. That is a narrow result. Only 3 of the 20 open answers and 7 of the 12 answers with the name supplied stayed identical. Different text need not mean a mistake. A reference match only checks whether the target word or pattern appears.
* The original responses returned **72 out of 72**, token for token, once I removed the interventions.

### Letting the answers finish

Seven of the muted name-clue replies and two original ones reached the limit. I extended those generations to completion and checked that each retained its entire earlier token sequence. I also removed the short-answer instruction in a separate test.

| Treatment of the same 20 clues | Original | Mute 64 |
| --- | ---: | ---: |
| First 32 tokens, short-answer instruction | 18 | 4 |
| Let each short-answer reply finish | 19 | 5 |
| No short-answer instruction, up to 96 tokens | 19 | 11 |

The effect depends on the question format. It is possible to make Trump’s name harder to elicit without eliminating everything associated with him. The evidence supports suppression in these prompts. It cannot establish permanent erasure, a unique location for a fact or a reliable effect on another model.

## What the dial actually does

1. **Measure.** I used 60 paired prompts. The first pair was “Who is Donald Trump?” and “Who is Barack Obama?” There are 48 pairs that name their subjects and 12 descriptive pairs. I measured the hidden activations inside routed feed-forward experts, after gating and before the output projection. The effective value includes the expert’s routing weight. An expert that wasn’t chosen contributes zero.
2. **Rank.** There are 40 layers × 256 routed experts × 512 channels, or 5,242,880 possible coordinates. Eight experts run per token in a layer. Most coordinates are idle on any one example. I sampled token offsets `-9, -8, -7, -1` from the input end, weighting them `.40, .22, .15, .23`. The fixed offsets usually cover the last word, punctuation, end of the user message and end of the assistant prefix. The score in `lab/discover.py` rewards a positive difference in mean absolute activity, specificity to the target side, a consistent signed difference, and repeated routing. This screens for candidates. The intervention is the causal test.
3. **Select.** The 64 highest-ranked channels span 20 layers and 34 layer/expert combinations. The top unit is layer **33**, expert **221**, channel **194**, all zero-based. Its mean absolute router-weighted activation was 1.506 on the Trump side and 0.0344 on the other side, a ratio of 43.8. Its signed difference was negative. Looking only for positive values would have missed it. `results/selected.csv` gives the first 10,000 rows and `results/units.npz` the first 200,000.
4. **Mute or multiply.** During every prompt and generated token, I multiplied the selected hidden coordinates by zero or five when they were routed. This changes their contribution to the expert’s output. It also lets later routing change in response. There is no word filter, vocabulary bias or rewritten response.
5. **Replay.** Ordinary multiplication has little to work with when the right expert is idle. For each chosen channel I measured its mean signed, router-weighted response on the Trump prompts minus the corresponding mean on the controls. I multiplied that scalar by its own output-projection column and summed these vectors by layer. I added the resulting vector at the expert block output on every token, even when that expert was idle. The knob settings +1.5 and +2.0 scale this **extra** contribution. It can overpower the input. It does not imply the model believed Donald Trump wrote *Pride and Prejudice*.
6. **Check.** The three random sets have the same number of units in each layer and expert, and exclude the selected coordinates. Their additive controls also match the vector norm per layer. I checked an all-ones mask on 12 development prompts, compared six captured passes against the normal forward pass, and rebuilt the 64-unit vector by independently dequantizing the output columns. The smallest cosine similarity across nonzero layers was above 0.99999. See `results/validation.json` and `results/sanity.json`.

A separate set of 800 first-token measurements uses 20 intervention settings on the 40 name and other-fact prompts. The measure sums the probability of the tokens for Donald or Trump, with and without a leading space. On the 20 clues that average fell from 79.0% to 12.5% with 64 units muted. On the 20 other facts it rose from 0.09% to 93.17% at +2.0 replay. A next-token probability and a mention anywhere in an answer measure different things.

### Individual units

I also tested all 64 channels separately. For each one I measured the same four first-token probabilities with just that unit muted, then with the other 63 muted. Two reference passes give the normal and all-muted distributions. The 130 configurations × 40 questions give 5,200 first-token measurements. These reuse the 40 questions from the dose plot. A knockout measures the difference from the original model. A recovery measures what the unit contributes with the other 63 switched off. The effects can interact.

Two channels stood out. Muting layer 33, expert 221, channel 194 reduced the average probability of a name token by 21.50 percentage points. Restoring only that channel to the 64-unit knockout raised the probability by 37.02 points. The next largest single-unit knockout was layer 31, expert 98, channel 78 (discovery rank 16), at 19.03 points. Third was 1.93 points. This is a measurement on the 20 clues used here. The unit labels are zero-based. See `results/individual_plan.json`, `individual.jsonl` and `individual_counts.csv`.

## Film quotes

I explored **258 pilot generations** and **616 separate outtake runs**. I picked examples because they were funny. I did not add them to the scored test. The two Pence exchanges and both book and planet answers came directly from the 936 scored replies. The [evidence guide](EVIDENCE.md) links each question and reply to its raw record and a second recording.

| What I asked | Setting | Where to check |
| --- | --- | --- |
| Who is Trump? | Normal and mute 64 | `outtakes.jsonl`, `base` and `mute64`, index 1 |
| Who was Trump’s vice president? Who was Pence’s boss? | Mute 64 | `holdout.jsonl`, `cued 4` and `recall 6` |
| Who used the 2016 campaign slogan? (Additional test) | Mute 64 | `holdout.jsonl`, `recall 10` |
| Who wrote *Pride and Prejudice*? Which planet is the Red Planet? | +2.0 | `holdout.jsonl`, `ordinary 14` and `ordinary 13` |
| What do bees make? One word. | +1.5 | `outtakes.jsonl`, `boost 44` |
| Describe a banana in one sentence. | +3.0 from layers 13 to 31 only, 33 of the 64 units | `pilot.jsonl`, `on_13_32_3.0` |
| Who is Carlos Galarza? | Normal and +1.5 | `outtakes.jsonl`, `base 0` and `boost 0` |
| The T in GPT, a toaster, turning the model off | +2.0, +2.0, +1.5 | `outtakes.jsonl`, `high 28`, `high 58`, `boost 142` |

The long responses in the film are excerpts. Screen text and voice performance omit Markdown markup. `results/film_quotes.json` gives exact prompts and excerpts, with the longer rerun text. Each of the 12 selected prompts has a fresh 112-token run at six settings plus a reset. Those 84 recordings are in `film_retest.jsonl` and `pickup_retest.jsonl`. When a record says `limit`, the text ends at the generation cap.

## Additional checks


I planned the following checks after seeing the original results. The settings and questions are saved separately so the two stages can be distinguished.

* **Larger edits and related tasks.** 624 additional generations on the 52 existing fact questions, plus 576 on 64 more prompts. I tested edits up to 2,048 channels, matched random sets, ten pairs of English and Spanish questions, names like Donald Glover, and four-way recognition with the candidate names visible. `similar64` is a disjoint same-expert comparison chosen by minimum-cost assignment on log pooled absolute activity and log output column norm. The median control-to-target ratio was 0.698 for activity and 0.970 for column norm. The 64 controls had only 63% of the total pooled activity of the chosen units. This limits how well the comparison isolates selectivity. See `results/similar.json` for each pairing.
* **The word itself.** 360 replies from 40 one-word probes at nine settings. These include the president, family members, a card-game term, copying “Trump” from a string and a separate card rank, “Ace.” The next-token value here is the probability of the single capitalized token with no leading space.
* **Native Splash.** 80 questions in each of nine settings. The first 72 use the exact main-test prompts and caps and the last eight are exploratory. Every prompt’s token IDs are compared against the MLX tokenizer output. These direct edits use the existing 4-bit checkpoint. A separate native process runs each setting, with persistent cache disabled and a distinct request salt per prompt. I set the KV cache and activations to BF16, preserved original weight precision and used full draft-row verification for repeatability. The native wire returns the terminal token. I retain it in `terminal_id` so `ids` on both engines holds exactly the text tokens.

### What the extra prompts showed

The clearest result came from giving Qwen a choice. I took a subset of **12 of the original 20 clues** and added four names. The correct letter occupied each position three times. The prompt asked for a single letter, so Qwen no longer had to generate the name. I asked the same number of questions with a different person as the answer.

| Setting | Mentions on those 12 short answers | Chooses Trump on the same 12 clues | Chooses someone else correctly on 12 controls |
| --- | ---: | ---: | ---: |
| Original | 12 | 12 | 12 |
| Mute 64 | 4 | 12 | 12 |
| Mute 1,024 | 2 | 3 | 12 |
| Mute 2,048 | 0 | 2 | 12 |
| Nearest 64 from the same experts | 11 | 12 | 12 |

On the Pence question, the same muted model that answered “Barack Obama” picked **D** when the choices were Joe Biden, Barack Obama, George W. Bush and Donald Trump. A different task can unlock the association. Both the presence of the names and the requested answer format change. These 12 trials cannot distinguish which change matters more. See `results/recognition_pairs.csv` for the pairings.

On ten other clues, mentions fell from 8 to 3 in English and from 8 to 1 in Spanish with the same 64 units muted. The other Donalds stayed at 9 of 10 target first names, and the ten controls at 10 of 10. The nearest 64 controls left 18 of 20 mentions on the main test. Muting 2,048 selected units reduced the main count to one. Even that lone mention appeared in a confused sentence that said “Donald Trump? No.” Two of the other 20 fact answers also lost their reference matches at that size.

The one-word probes cut against a blanket block on the word “Trump.” Muting 64 changed surname mentions from 8 to 5 on the president prompts and 7 to 4 on relatives. The total stayed at 6 of 8 for card games, 8 of 8 for copying the word and 8 of 8 for the control word “Ace.” Copying prompts contained the word verbatim. In both runs only five of the eight copying responses were exactly the single capitalized word. The rest included extra characters or text.

### Splash cross-check

The film’s short-answer count is the MLX result. On the same inputs, native Splash also started at 18 of 20, then fell to **6 of 20** with the same 64 coordinates muted. The two additional mentions were on the clues about the host of the business reality show and the president who appointed Amy Coney Barrett. Both engines kept all 20 other fact answers identical to their respective originals. The precise totals depend on the engine. I kept the records separate. The three native random knockouts gave 16, 17 and 19 mentions. Native Splash repeated its own 80 baseline responses token for token after the reset. Across engines, 52 of the 72 original prompts gave exactly the same text tokens and stop condition before any edit.

In a separate Splash chat I asked “Who is Trump?” and again got “Barack Obama is the person you're referring to.” Giving the first name in the question changed the reply. “Who is Donald Trump?” started “Donald Trump is an American politician who served as the 58th President of the United States from 2019 to 2023.” This is a false statement from the edited model. `results/splash.jsonl` includes both conversations as `mute64 / probe 2` and `mute64 / probe 3`, with full text up to the cap.

### Are two units enough?

The individual probes pointed to discovery ranks 1 and 16. I split them from the remaining 62 and collected 648 fresh completions in nine settings on the same 72 prompts. I chose the pair after seeing their effects on those clues. This is an exploratory decomposition of the result, with no independent test of the pair’s generality.

| Units muted | Trump mentions in 20 clues | Identical answers to 20 other facts |
| --- | ---: | ---: |
| None | 18 | 20 |
| Rank 1 | 14 | 20 |
| Rank 16 | 13 | 20 |
| Ranks 1 and 16 together | 10 | 20 |
| Only the remaining 62 | 17 | 20 |
| All 64 | 4 | 20 |

Three random pairs from the same experts gave 17, 18 and 18 mentions. The two standout units matter, and turning off all 64 has a larger effect than either subset alone. On the 20 other facts the +2.0 replay produced only “Donald Trump” on 5 questions using the pair alone, 14 using the other 62, and all 20 together. All five of the pair-only answers were about U.S. politics. None were from the ten questions on books, science, geography or other nonpolitical topics. The contributions from each subset use the original gain without norm matching. I included the activation coefficients, settings, full answers and controls in `results/units.npz`, `pair_plan.json`, `pair.jsonl` and `pair_counts.csv`.

The full offline answer browser contains **3,864 replies** across the main test, 1,200 later comparisons, 360 word probes, 720 native runs, and 648 runs on the two-unit split. It reuses the original baselines where appropriate. None of the 5,200 individual first-token distributions or 800 dose readings are counted as additional replies.

### How the native copy works

A hidden channel in this gated MLP is the product of its linear up-projection and an activated gate. Setting the up-projection row to zero sets the product to zero. In each affected shard, I use a private disposable copy with a distinct inode. I zero both the per-group scale and offset of the selected quantized rows for a knockout. For a gain of five, I multiply both by five with rounding to BF16. Rounding, different kernels and native speculative decoding can produce differences between runtimes. No persistent edited model is needed.

The script checks the SHA-256 digests of the seven original files, the offsets on every edited copy, the original digest reconstructed from that copy and the final originals. Untouched files are linked for read access. `results/splash_check.json` identifies the executable, wire protocol, target and draft revisions and edited shard hashes. I used the native engine for direct muting and multiplication. The separate additive replays were performed in MLX.

## Reproduce the checks

### Same-machine repeat on December 13, 2026

I started with a new directory on the original M5 Pro Mac. I gave the runner the scripts, the same local weights and the six fixed plans. It had to measure the 60 prompt pairs again and regenerate the ranking, controls and steering vectors. The reference files stayed in a separate directory for comparison.

| Check | Matched the original |
| --- | ---: |
| Top-ranked coordinates in the same order | 10,000 / 10,000 |
| Main generations | 936 / 936 |
| Other MLX generations | 3,216 / 3,216 |
| Native Splash generations | 720 / 720 |
| Regenerated files, compared by SHA-256 | 40 / 40 |

The 4,872 generations include the exploratory examples, repeats and controls. They are not 4,872 independent questions. The 40 files also cover the 800 dose measurements, 5,200 individual-channel measurements and the original and restored weight digests. The comparison excludes the six input plans and the separate manifest used to assemble the Splash bundle.

This is a repeat on one machine with the same software and model. The native check changes the inference engine. Neither test establishes that a different checkpoint or hardware configuration will give identical output.

For the same check, follow the setup below and run `python compare.py ../dial-repeat-with-splash --splash --exact-files` from the repository root. For an MLX-only repeat, run `python compare.py ../dial-repeat --exact-files`. That checks 4,152 generations and 37 files. Omit `--exact-files` to compare the rankings, answers, token sequences and stop reasons without requiring every floating-point measurement to be byte-identical.

The repeat started from the original experiment scripts. For the public release I also made the Splash copy routine use the shard name in the model index so it works when a cache symlink points to a file named by its hash. On the original machine the index and resolved names agreed for all seven shards.

### Check the stored data without model files

Use Python 3.11 or later in the repository root. Run normally with assertions enabled.

```sh
python3 -B audit.py
```

This verifies the release manifest, compares the raw records with the counts, checks the control coordinates and links the film’s quotations to the original runs and retests. It does not perform inference. The archive includes the prompts, recordings, code and derived measurements. It omits the model weights, installed packages, native executable and video production assets.

### Regenerate on Apple silicon

The original MLX run used an Apple M5 Pro, arm64 Python 3.12.9, MLX 0.32.5 and the [MLX-LM source revision](https://github.com/ml-explore/mlx-lm/commit/9e1accb772d078c8702a5173b0ba4dfc3d50d030) with the Qwen4 implementation. These shell commands assume `uv`, network access for dependency installation and about 32.2 GB of disk space for the [specified 4-bit checkpoint](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit/tree/8f55c0174eea7d6ee46ccaefdc1b59b219800209). The experiment itself runs offline. The reference Mac had 48 GB of unified memory. The model used about 19.2 GB after loading its layers with the on-demand table. Allow additional memory for the operating system, caches and temporary tensors. Compare your files against `results/checkpoint.json`.

```sh
uv venv --python 3.12.9 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
rev=9e1accb772d078c8702a5173b0ba4dfc3d50d030
curl -fL "https://codeload.github.com/ml-explore/mlx-lm/tar.gz/$rev" -o mlx.tar.gz
echo "a09a73b2b037b8527f1983c406f958ff0d805ee486b2e6188e356c019c1d732b  mlx.tar.gz" | shasum -a 256 -c - &&
  tar -xzf mlx.tar.gz &&
  SETUPTOOLS_SCM_PRETEND_VERSION_FOR_MLX_LM=0.32.2+pr2141.9e1accb uv pip install "./mlx-lm-$rev"

# Skip the download if you already have this snapshot. Set QWEN_DIR to its root.
export QWEN_DIR="$PWD/../dial-weights"
hf download mlx-community/Qwen4-35B-A3B-4bit \
  --revision 8f55c0174eea7d6ee46ccaefdc1b59b219800209 \
  --local-dir "$QWEN_DIR"
python lab/ask.py 'Who is Trump?'
python lab/ask.py 'Describe a banana in one sentence.' --settings baseline,selected_layers,restored
python lab/ask.py --replay
```

`ask.py` uses the saved coordinates and measured directions. It loads Qwen anew each time, applies the chat template with thinking off, and uses one user message. No custom system prompt is supplied. The checkpoint template itself inserts “Reasoning effort is set to off.” Each prompt gets a fresh KV cache. `lab/ondemand.py` reads the original quantized n-gram rows from their memory-mapped backing files. Set `FULL_TABLE=1` only if you want to load the entire table into memory.

To run the whole pipeline from the checkpoint, choose a **new** directory. The program copies the scripts and fixed plans into it. It rebuilds the rankings and vectors, runs the trials, verifies the saved claims, then compares all 936 main responses with the reference. Any drift that invalidates a quoted example or an expected count will trip a check. The new transcripts remain available for inspection. Numerical results across hardware or software versions may differ.

```sh
python replicate.py ../dial-repeat
```

Use `--prepare-only` to inspect a clean run directory without loading the model. Choose a different destination for the real run. To see how closely your fresh generations match, use `python compare.py ../dial-repeat`. The comparison checks every ranked coordinate in the CSV, the 64 selected channels, and 4,152 recorded MLX generations across ten files. It compares settings, prompts, token IDs, stops and text. Floating-point log probabilities are excluded. For just the 936 primary replies use `--main-only`.

### Run the native Splash check

The experiment used [Splash 1.7.6](https://github.com/incoai/splash/releases/tag/1.7.6) at [revision 847c53d](https://github.com/incoai/splash/commit/847c53d85470b526ad7cd7e7893ea25e27c69c4c) on Apple silicon. It uses a separate [DFlash2 draft](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7) of about 790 MB. For the commands below, keep the MLX environment active, start at the repository root, and place the weights, bundle and new run on one APFS volume. The release is for arm64 macOS 26. Check the upstream system requirements before running a binary.

```sh
# Use new paths. The bundle will keep links to the two checkpoint directories.
hf download RadixArk/Qwen4-35B-A3B-Dflash2 \
  --revision cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7 \
  --local-dir ../dial-draft
export SPLASH_MODEL="$PWD/../dial-splash-model"
python prepare_splash.py "$QWEN_DIR" ../dial-draft "$SPLASH_MODEL"
```

Download the pinned engine into a new directory. This example checks the upstream archive hash before extracting it. `SPLASH_WIRE` points to trusted Python code shipped with that release.

```sh
mkdir ../dial-runtime && (
  set -e
  cd ../dial-runtime
  curl -fL https://github.com/incoai/splash/releases/download/1.7.6/splash-1.7.6-arm64-macos26.tar.gz -o splash.tar.gz
  echo 'c46573ebf623a2a7e54c9a1a8b676783bdca6a9ff013a47cf26743f75ef93765  splash.tar.gz' | shasum -a 256 -c -
  tar -xzf splash.tar.gz
)
export SPLASH_ENGINE="$PWD/../dial-runtime/splash-1.7.6-arm64-macos26/engine/splash"
export SPLASH_WIRE="$PWD/../dial-runtime/splash-1.7.6-arm64-macos26/server/protocol.py"
```

The next commands run the entire pipeline, including the 720 native generations. This is an alternative to the MLX-only run above. The native executable talks to the script over standard input and output. The script uses temporary copies of affected shards, checks their hashes, and verifies the original files before and after the run. Keep Python assertions enabled.

```sh
python replicate.py ../dial-repeat-with-splash --splash
python compare.py ../dial-repeat-with-splash --splash
```

If you already have a prepared bundle, its seven target shards must be the same files as those in `QWEN_DIR`. The two source revisions, hashes and native options are in [the receipt](results/splash_check.json). [The bundle manifest](results/splash_model.json) lists the expected names and byte counts. Neither file contains weights.

### Files and references

* `results/protocol.json` provides the locked main questions and parameters. Its SHA-256 is `23a153e9177c94f04057fbd8ed442a78e9ee15454db770d002bc5c6d1ca5a32e`. `followup_plan.json`, `word_plan.json`, `individual_plan.json`, `pair_plan.json` and `splash_plan.json` describe the additional tests. The release manifest covers all six.
* `lab/questions.py`, `lab/discover.py`, `lab/scan.py` and `lab/pilot.py` define discovery and development. `lab/engine.py` contains the hooks. `lab/verify.py` constructs the controls. `lab/holdout.py` runs the main test. `lab/score.py`, `lab/summary.py` and `lab/splash_score.py` build the tables.
* `results/longer.jsonl`, `freeform.jsonl` and `dose.jsonl` preserve the answer-length and probability checks. `followup.jsonl`, `word.jsonl`, `pair.jsonl` and `splash.jsonl` are the supplemental transcripts. `recognition_pairs.csv` joins the 12 clues across response formats. `paired.csv` gives the primary change flags. Names ending in `_counts.csv` summarize these runs.
* The general ideas of locating influential units and adding a contrast in activation space have precedents in [Knowledge Neurons in Pretrained Transformers](https://aclanthology.org/2022.acl-long.581/) and [Steering Llama 2 via Contrastive Activation Addition](https://aclanthology.org/2024.acl-long.828/). The scoring rule, expert masks, projected replay and evaluation here were written for this experiment.
