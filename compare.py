"""Compare answers in a separate run against the released recordings using only Python."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

REFERENCE = Path(__file__).resolve().parent / "results"
LOGS = ("holdout", "pilot", "outtakes", "freeform", "longer", "film_retest", "pickup_retest",
        "followup", "word", "pair")
KEY = ("trial", "series", "cell", "item", "idx", "prompt")
VALUE = ("params", "seed", "temp", "cap", "ids", "stop", "answer")


def answers(path):
    result = {}
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            row = json.loads(line)
            key = tuple(row.get(field) for field in KEY)
            if key in result:
                raise ValueError(f"{path} has a duplicate trial on line {line_no}.")
            result[key] = (line_no, {field: row[field] for field in VALUE if field in row})
    return result


def ranks(folder):
    with (folder / "selected.csv").open(newline="", encoding="utf-8") as f:
        return [(r["layer"], r["expert"], r["unit"]) for r in csv.DictReader(f)]


def compare(folder, logs):
    reference = ranks(REFERENCE)
    candidate = ranks(folder)
    matches = sum(a == b for a, b in zip(reference, candidate))
    print(f"Ranked coordinates in the same position: {matches}/{len(reference)}")
    print(f"Top 64 in common: {len(set(reference[:64]) & set(candidate[:64]))}/64")
    different = reference != candidate
    total = same = 0
    for name in logs:
        file = f"{name}.jsonl"
        original = answers(REFERENCE / file)
        other = answers(folder / file) if (folder / file).is_file() else {}
        extra = len(other.keys() - original.keys())
        diffs = []
        for key, (line, a) in original.items():
            if key not in other:
                diffs.append(f"reference line {line} is missing")
                continue
            new_line, b = other[key]
            if a != b:
                changed = ", ".join(k for k in VALUE if a.get(k) != b.get(k))
                diffs.append(f"reference line {line}, new line {new_line} differ in {changed}")
        count = len(original) - len(diffs)
        print(f"{name}: {count}/{len(original)} exact, {extra} extra")
        for example in diffs[:3]:
            print("  " + example)
        total += len(original)
        same += count
        different |= bool(diffs or extra)
    print(f"{same}/{total} recorded generations match, including token IDs and stop reasons.")
    return int(different)



def check_files(folder, splash):
    """Include byte-level checks for all regenerated measurements and derived tables."""
    inputs = {"protocol.json", "followup_plan.json", "splash_plan.json", "word_plan.json",
              "individual_plan.json", "pair_plan.json", "splash_model.json"}
    native = {"splash.jsonl", "splash_check.json", "splash_counts.csv"}
    if not splash:
        inputs.update(native)
    names = [s.split("  ", 1)[1] for s in (REFERENCE.parent / "SHA256SUMS").read_text().splitlines()]
    targets = sorted(Path(n).name for n in names if n.startswith("results/") and Path(n).name not in inputs)
    expected = 40 if splash else 37
    if len(targets) != expected or len(set(targets)) != expected:
        raise ValueError("Unexpected result set. Check the release manifest.")

    def digest(file):
        with file.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").digest()

    different = 0
    for name in targets:
        file = folder / name
        if not file.is_file() or digest(file) != digest(REFERENCE / name):
            print("Missing or different:", name)
            different += 1
    print(f"{len(targets) - different}/{len(targets)} regenerated files are byte-identical.")
    return int(bool(different))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Output directory given to replicate.py")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--main-only", action="store_true", help="Just the 936 main answers and ranking")
    group.add_argument("--splash", action="store_true", help="Include the optional native check")
    parser.add_argument("--exact-files", action="store_true",
                        help="Also require byte-identical regenerated logs, measurements and tables")
    args = parser.parse_args()
    if args.main_only and args.exact_files:
        parser.error("--exact-files checks the full run. Omit --main-only.")
    folder = args.directory.expanduser().resolve() / "results"
    if folder == REFERENCE:
        parser.error("Choose the output of a separate run.")
    if not (folder / "selected.csv").is_file():
        parser.error("Could not find results/selected.csv in the new directory.")
    logs = ("holdout",) if args.main_only else LOGS + (("splash",) if args.splash else ())
    result = compare(folder, logs)
    if args.exact_files:
        result |= check_files(folder, args.splash)
    raise SystemExit(result)
