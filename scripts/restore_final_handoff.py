"""Restore ignored final-study files into a GitHub checkout; keep repository files intact."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.build_bundle import ARCHIVE_ROOT, verify_bundle


DATA = "data/processed/tinystories_10m_bpe4096/"
RUNS = "runs/final/final_v1/"


def restore(archive, root):
    root = Path(root).resolve()
    report = verify_bundle(archive)
    manifest = report["manifest"]
    selected = {name: value for name, value in manifest.items() if name.startswith((DATA, RUNS))}
    for name in ("metadata.json", "tokenizer.json", "train.npy", "dev.npy", "test.npy"):
        if DATA + name not in selected:
            raise ValueError(f"Handoff omits frozen data: {name}")
    protocol = json.loads((root / "artifacts/final/protocol.json").read_text(encoding="utf-8"))
    if selected[DATA + "metadata.json"] != protocol["data_identity"]:
        raise ValueError("Handoff data differs from the repository's frozen protocol")
    registry = json.loads((root / "artifacts/final/run_registry.json").read_text(encoding="utf-8"))
    for row in registry["runs"]:
        if row["status"] != "complete":
            continue
        for checkpoint in row["checkpoints"].values():
            if selected.get(checkpoint["path"]) != checkpoint["sha256"]:
                raise ValueError(f"Missing or incompatible checkpoint for {row['run_id']}")
        for attempt in row["attempts"]:
            if not any(name.startswith(attempt.rstrip("/") + "/") for name in selected):
                raise ValueError(f"Missing saved parent for {row['run_id']}")
    missing = []
    for name, expected in selected.items():
        target = root / name
        if not target.resolve().is_relative_to(root):
            raise ValueError(f"Local path escapes repository: {name}")
        if target.exists():
            if not target.is_file():
                raise FileExistsError(f"Restore target is not a file: {name}")
            digest = hashlib.sha256()
            with target.open("rb") as stream:
                for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                    digest.update(chunk)
            if digest.hexdigest() != expected:
                raise FileExistsError(f"Conflicting local file; nothing restored: {name}")
        else:
            missing.append((name, target))
    # All conflicts and archive hashes are checked before copying anything.
    # Exclusive creation also prevents overwriting a file created after preflight.
    with zipfile.ZipFile(archive) as bundle:
        for name, target in missing:
            target.parent.mkdir(parents=True, exist_ok=True)
            with bundle.open(ARCHIVE_ROOT + "/" + name) as source, target.open("xb") as output:
                shutil.copyfileobj(source, output, length=8 * 1024 * 1024)
    return {"status": "passed", "restored_files": len(missing),
            "already_present_files": len(selected) - len(missing),
            "repository_files_replaced": False, "real_test_scored": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", help="handoff/final_person1_files.zip, or the original Colab return ZIP")
    args = parser.parse_args()
    print(json.dumps(restore(args.archive, Path(__file__).resolve().parents[1]), indent=2))


if __name__ == "__main__":
    main()
