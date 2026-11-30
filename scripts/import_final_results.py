"""Import a verified Colab return packet without replacing local source or frozen data."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.build_bundle import verify_bundle


def import_results(archive, root):
    root = Path(root).resolve()
    (root / "tmp").mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
    with tempfile.TemporaryDirectory(prefix="final_return_", dir=root / "tmp") as staging:
        report = verify_bundle(archive, staging)
        extracted = Path(staging) / "DeepLearningProject"
        # Source/config/input equality is checked before any import mutation.
        for name, expected in report["manifest"].items():
            first = name.split("/")[0]
            if first in ("src", "configs", "scripts", "data"):
                target = root / name
                if not target.is_file() or hashlib.sha256(target.read_bytes()).hexdigest() != expected:
                    raise ValueError(f"Return packet source/input differs: {name}")
        to_copy, backups = [], []
        for name in report["manifest"]:
            if not (name.startswith("runs/final/") or name.startswith("artifacts/final/")):
                continue
            source, target = extracted / name, root / name
            if not target.resolve().is_relative_to(root):
                raise ValueError(f"Local import path escapes project: {name}")
            if target.exists():
                if hashlib.sha256(target.read_bytes()).hexdigest() == report["manifest"][name]:
                    continue
                if (name.startswith(("runs/final/", "artifacts/final/source/", "artifacts/final/resolved_configs/"))
                        and not name.endswith("/activity.json")
                        or name in ("artifacts/final/protocol.json", "artifacts/final/source_manifest.json",
                                    "artifacts/final/training_environment.json")):
                    raise ValueError(f"Conflicting saved run/frozen identity: {name}")
                backups.append((target, root / "output/final_import_backups" / stamp / name))
            to_copy.append((source, target))
        for source, backup in backups:
            backup.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, backup)
        for source, target in to_copy:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
    return {"verified_archive_files": report["files"], "imported_files": len(to_copy),
            "backed_up_mutable_records": len(backups), "source_and_inputs_replaced": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    args = parser.parse_args()
    print(json.dumps(import_results(args.archive, Path(__file__).resolve().parents[1]), indent=2))


if __name__ == "__main__":
    main()
