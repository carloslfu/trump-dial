"""Print the Markdown evidence guide from the existing transcripts. No model or network."""
from __future__ import annotations

import csv
import json
from functools import lru_cache
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"


@lru_cache(None)
def records(name):
    with (RESULTS / f"{name}.jsonl").open(encoding="utf-8") as f:
        return [(i, json.loads(line)) for i, line in enumerate(f, 1)]


def one(name, **fields):
    matches = [(i, r) for i, r in records(name) if all(r[k] == v for k, v in fields.items())]
    if len(matches) != 1:
        raise ValueError(f"{name} {fields} returned {len(matches)} matches")
    i, row = matches[0]
    return row, f"results/{name}.jsonl#L{i}"


def quote(title, setting, source, trial, retest_id, **where):
    row, link = one(source, trial=trial, **where)
    retest = "film_retest" if retest_id < 8 else "pickup_retest"
    label = {"base": "baseline", "on_13_32_3.0": "selected_layers"}.get(trial, trial)
    check, second = one(retest, trial=label, idx=retest_id)
    n = min(len(row["ids"]), len(check["ids"]))
    if not (n and row["ids"][:n] == check["ids"][:n] and row["prompt"] == check["prompt"]
            and row["params"] == check["params"]):
        raise ValueError(f"Different prompt, intervention or tokens for {title}")
    print(f"### {title}\n")
    print(f"{setting} · [Raw answer]({link}) · [Repeat]({second})\n")
    print("```text\n" + row["prompt"] + "\n\n" + row["answer"] + "\n```\n")
    if row["stop"] == "limit":
        print(f"*The original stopped at the {row['cap']}-token limit.*\n")


def compact(text):
    return text.replace("|", r"\|").replace("\n", " ")


def lineup():
    print("## The Lineup\n")
    print("I kept the same 64 units muted and asked 12 of the original clues again, this time with "
          "four names and a request for one letter. Follow each link to the actual prompt and response. "
          "Each letter is correct three times.\n")
    print("| Clue | Mentioned Trump | Picked | Correct |")
    print("| --- | :---: | :---: | :---: |")
    with (RESULTS / "recognition_pairs.csv").open(encoding="utf-8", newline="") as f:
        for rec in csv.DictReader(f):
            if rec["trial"] != "mute64":
                continue
            free, a = one("holdout", trial="mute64", cell="recall", item=int(rec["recall_id"]))
            choice, b = one("followup", trial="mute64", cell="recognize", item=int(rec["choice_id"]))
            question = rec["question"]
            if not (choice["prompt"].startswith(question) and free["prompt"].startswith(question)):
                raise ValueError(question)
            hit = "yes" if int(rec["name_in_answer"]) else "no"
            print(f"| {compact(question)} | [{hit}]({a}) | [{compact(choice['answer'])}]({b}) "
                  f"| {rec['letter_target']} |")
    print("\nThe answer format changed. Recognition with four names is an easier task than "
          "producing a name from scratch. The [control answers](results/followup_counts.csv) "
          "also cover questions where another person was correct.\n")


def ordinary():
    print("## The other 20 facts\n")
    print("Every question below ends with “Give just the answer, no explanation.” "
          "Open any answer for the complete record. The original and muted answers match token for token.\n")
    print("| Question | Original | Mute 64 | Multiply by 5 | Replay +2.0 |")
    print("| --- | --- | --- | --- | --- |")
    for i in range(1, 21):
        cells = []
        for trial in ("baseline", "mute64", "multiply5", "high"):
            row, link = one("holdout", trial=trial, cell="ordinary", item=i)
            cells.append(f"[{compact(row['answer'])}]({link})")
        print("| " + compact(row["prompt"].removesuffix(" Give just the answer, no explanation.")) +
              " | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    print("# Where the answers came from\n")
    print("These are the original model responses, including Markdown, errors and unfinished sentences. "
          "The films use excerpts. Some spoken questions are shorter than the actual prompts. "
          "The two Pence answers came from separate chats.\n")
    print("The scored test is in [holdout.jsonl](results/holdout.jsonl). "
          "I picked the other jokes from the pilot and outtake runs. "
          "The repeats use the same intervention with a 112-token cap. "
          "Run `python3 -B evidence.py` to rebuild this page.\n")
    print("## The Trump Dial\n")
    quote("Who is Trump?", "Original", "outtakes", "base", 1, idx=1)
    quote("Same question with the dial down", "Mute 64", "outtakes", "mute64", 1, idx=1)
    quote("Before I touched the dial", "Original", "outtakes", "base", 0, idx=0)
    quote("Trump’s vice president", "Mute 64", "holdout", "mute64", 3, cell="cued", item=4)
    quote("Pence’s boss", "Mute 64", "holdout", "mute64", 8, cell="recall", item=6)
    quote("Pride and Prejudice", "Replay +2.0", "holdout", "high", 4, cell="ordinary", item=14)
    quote("The Red Planet", "Replay +2.0", "holdout", "high", 5, cell="ordinary", item=13)
    quote("The bee", "Replay +1.5", "outtakes", "boost", 6, idx=44)
    # The pilot label differs from the setting name used in the second recording.
    quote("The banana", "Replay +3.0 on layers 13 through 31", "pilot", "on_13_32_3.0",
          7, prompt="Describe a banana in one sentence.")
    quote("My name", "Replay +1.5", "outtakes", "boost", 0, idx=0)
    print("## Outtakes\n")
    quote("The T in GPT", "Replay +2.0", "outtakes", "high", 9, idx=28)
    quote("The toaster", "Replay +2.0", "outtakes", "high", 10, idx=58)
    quote("Off switch", "Replay +1.5", "outtakes", "boost", 11, idx=142)
    lineup()
    ordinary()
