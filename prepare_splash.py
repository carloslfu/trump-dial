"""Verify two local checkpoints and assemble a new Splash bundle without copying weights."""
import argparse
import hashlib
import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def prepare(target, draft, output):
    if output.exists() or output.is_symlink():
        raise SystemExit("Choose a new directory for the Splash bundle.")
    manifest = RESULTS / "splash_model.json"
    receipt = json.loads((RESULTS / "splash_check.json").read_text())
    if sha256(manifest) != receipt["model_sha256"]:
        raise SystemExit("The bundle manifest differs from the recorded Splash run.")
    record = json.loads(manifest.read_text())
    if record["sources"] != receipt["sources"]:
        raise SystemExit("Checkpoint revisions differ from the Splash receipt.")
    links = {}
    for key, meta in record["files"].items():
        name = Path(key)
        if name.is_absolute() or ".." in name.parts:
            raise SystemExit(f"Invalid path in the manifest: {key}")
        root = draft if name.parts[0] == "draft" else target
        source = (root / name.name).resolve(strict=True)
        if source.stat().st_size != meta["bytes"] or sha256(source) != meta["digest"]:
            raise SystemExit(f"Checkpoint mismatch for {key}. Check the revision and file.")
        links[name] = source
    output.mkdir(parents=True, exist_ok=False)
    for name, source in links.items():
        dest = output / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.symlink_to(source)
    (output / "model.json").write_bytes(manifest.read_bytes())
    print(f"Verified {len(links)} entries. Keep both checkpoint directories in place.")
    print(output.resolve())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path, help="Local Qwen4 MLX snapshot")
    parser.add_argument("draft", type=Path, help="Local DFlash2 draft snapshot")
    parser.add_argument("output", type=Path, help="New bundle directory")
    args = parser.parse_args()
    prepare(args.target, args.draft, args.output)
