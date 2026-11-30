"""Build and verify portable source/data bundles, optionally including saved runs."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import stat
import zipfile

ARCHIVE_ROOT = "DeepLearningProject"
EXCLUDED = {"__pycache__", ".git", ".venv", ".pytest_cache", ".ipynb_checkpoints", ".aws", ".codex", ".agents"}


def safe_member(name):
    if (not isinstance(name, str) or "\\" in name or ":" in name
            or PurePosixPath(name).is_absolute()
            or any(part in ("", ".", "..") for part in name.split("/"))):
        raise ValueError(f"Unsafe ZIP member: {name}")
    return name.split("/")


def verify_bundle(path, destination=None):
    destination = Path(destination).resolve() if destination is not None else None
    if destination is not None:
        if destination.exists() and any(destination.iterdir()):
            raise FileExistsError("Bundle extraction needs an empty directory")
        destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path) as archive:
        members, names = {}, set()
        for info in archive.infolist():
            parts = safe_member(info.filename.rstrip("/") if info.is_dir() else info.filename)
            if parts[0] != ARCHIVE_ROOT:
                raise ValueError("Unexpected archive root")
            folded = info.filename.casefold()
            if folded in names:
                raise ValueError("Duplicate ZIP member")
            names.add(folded)
            kind = stat.S_IFMT(info.external_attr >> 16)
            if kind not in (0, stat.S_IFREG, stat.S_IFDIR):
                raise ValueError("ZIP links and special files are unsupported")
            if not info.is_dir():
                members[info.filename] = info
        manifest_name = ARCHIVE_ROOT + "/bundle_manifest.json"
        manifest_bytes = archive.read(manifest_name)
        manifest = json.loads(manifest_bytes.decode("utf-8"))
        if not isinstance(manifest, dict) or not manifest:
            raise ValueError("Empty or invalid bundle manifest")
        expected = set()
        for relative, expected_hash in manifest.items():
            safe_member(relative)
            if not isinstance(expected_hash, str) or len(expected_hash) != 64:
                raise ValueError("Invalid bundle hash")
            expected.add(ARCHIVE_ROOT + "/" + relative)
        if expected != set(members) - {manifest_name}:
            raise ValueError("Bundle manifest does not cover the exact archive files")
        for relative, expected_hash in manifest.items():
            name = ARCHIVE_ROOT + "/" + relative
            digest = hashlib.sha256()
            target = destination / name if destination is not None else None
            if target is not None:
                target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(name) as source:
                output = target.open("wb") if target is not None else None
                try:
                    for chunk in iter(lambda: source.read(8*1024*1024), b""):
                        digest.update(chunk)
                        if output is not None:
                            output.write(chunk)
                finally:
                    if output is not None:
                        output.close()
            if digest.hexdigest() != expected_hash:
                raise ValueError(f"Bundle checksum differs: {relative}")
        if destination is not None:
            (destination / manifest_name).write_bytes(manifest_bytes)
    return {"files": len(manifest), "manifest": manifest}


def write_handoff_inventory(root, output, manifest, include_runs):
    root, output = Path(root).resolve(), Path(output).resolve()
    digest = hashlib.sha256()
    with output.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    inventory = {"archive": output.relative_to(root).as_posix(),
                 "sha256": digest.hexdigest(), "bytes": output.stat().st_size,
                 "payload_files": len(manifest),
                 "included_paths": ["data/processed/tinystories_10m_bpe4096/",
                                    *[(root / name).resolve().relative_to(root).as_posix() + "/"
                                      for name in include_runs]],
                 "restore_command": "python scripts/restore_final_handoff.py " + output.relative_to(root).as_posix()}
    output.with_suffix(".json").write_text(json.dumps(inventory, indent=2) + "\n", encoding="utf-8", newline="\n")
    return inventory


def build_bundle(root, output, include_runs=(), require_data=False, files_only=False):
    root = Path(root).resolve()
    output = (root / output).resolve()
    if not output.is_relative_to(root):
        raise ValueError("Output must remain inside the project")
    if require_data:
        data = root / "data/processed/tinystories_10m_bpe4096"
        for name in ("metadata.json", "tokenizer.json", "train.npy", "dev.npy", "test.npy"):
            if not (data / name).is_file():
                raise FileNotFoundError(f"Missing frozen experiment input: {data / name}")
    candidates = []
    directories = ("data/processed/tinystories_10m_bpe4096",) if files_only else (
        "src", "configs", "scripts", "tests", "notebooks", "docs",
        "artifacts/person1", "artifacts/person2", "artifacts/final",
        "data/processed/tinystories_10m_bpe4096")
    for directory in directories:
        folder = root / directory
        if folder.is_symlink():
            raise ValueError(f"Bundle root cannot be a link: {folder}")
        candidates.extend(folder.rglob("*"))
    root_files = () if files_only else (
        "README.md", "handoff.md", "pyproject.toml", ".gitignore", ".gitattributes",
        "MoE_Milestone_Roadmap.md", "MoE_Final_Roadmap.md")
    for name in root_files:
        candidates.append(root / name)
    for directory in include_runs:
        path = (root / directory).resolve()
        if not path.is_relative_to(root / "runs"):
            raise ValueError("include-run must name a directory under this project's runs/")
        if not path.is_dir():
            raise FileNotFoundError(f"Run directory does not exist: {path}")
        candidates.extend(path.rglob("*"))
    selected = {}
    for path in candidates:
        if any(part in EXCLUDED for part in path.relative_to(root).parts):
            continue
        if path.name == ".env" or path.name.startswith(".env.") or path.suffix in (".key", ".pem", ".pyc", ".tmp"):
            continue
        if path.is_symlink():
            raise ValueError(f"Bundle cannot include links: {path}")
        if not path.is_file() or path.resolve() == output:
            continue
        if not path.resolve().is_relative_to(root):
            raise ValueError(f"Bundle input escapes project: {path}")
        relative = path.relative_to(root).as_posix()
        safe_member(relative)
        key = relative.casefold()
        if key in selected and selected[key] != path:
            raise ValueError("Case-colliding bundle filenames")
        selected[key] = path
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    manifest = {}
    try:
        with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=True) as archive:
            for path in sorted(selected.values()):
                relative = path.relative_to(root).as_posix()
                digest = hashlib.sha256()
                with path.open("rb") as source, archive.open(ARCHIVE_ROOT + "/" + relative, "w", force_zip64=True) as target:
                    for chunk in iter(lambda: source.read(8*1024*1024), b""):
                        digest.update(chunk)
                        target.write(chunk)
                manifest[relative] = digest.hexdigest()
            archive.writestr(ARCHIVE_ROOT + "/bundle_manifest.json", json.dumps(manifest, indent=2))
        verify_bundle(temporary)
        temporary.replace(output)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    result = {"path": str(output), "files": len(manifest), "bytes": output.stat().st_size}
    if files_only:
        result["sha256"] = write_handoff_inventory(root, output, manifest, include_runs)["sha256"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="output/person1_colab_bundle.zip")
    parser.add_argument("--include-run", action="append", default=[])
    parser.add_argument("--require-data", action="store_true")
    parser.add_argument("--files-only", action="store_true",
                        help="Package only frozen data and explicitly selected runs for a GitHub handoff")
    parser.add_argument("--verify", help="Verify an existing bundle instead of building")
    args = parser.parse_args()
    if args.verify:
        result = verify_bundle(args.verify)
        print(json.dumps({"verified_files": result["files"]}))
    else:
        print(json.dumps(build_bundle(Path(__file__).resolve().parents[1], args.output,
                                      args.include_run, args.require_data, args.files_only)))


if __name__ == "__main__":
    main()
