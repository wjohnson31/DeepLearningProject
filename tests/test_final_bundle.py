import hashlib
import json
from pathlib import Path
import zipfile

import pytest

from scripts.build_bundle import build_bundle, verify_bundle


def test_bundle_includes_final_contract_and_selected_runs(tmp_path):
    for name in ("src/package/code.py", "configs/final/study.yaml", "docs/final_handoff.md",
                 "artifacts/final/protocol.json", "MoE_Final_Roadmap.md", "runs/final/final_v1/core_seed0/D1/attempt_1/last.pt"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fixture")
    for name in ("src/__pycache__/x.pyc", "scripts/.env", "scripts/key.pem"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"exclude")
    output = "output/handoff.zip"
    build_bundle(tmp_path, output, ["runs/final/final_v1"])
    report = verify_bundle(tmp_path / output, tmp_path / "extracted")
    assert "MoE_Final_Roadmap.md" in report["manifest"]
    assert "artifacts/final/protocol.json" in report["manifest"]
    assert any(name.endswith("last.pt") for name in report["manifest"])
    assert not any("exclude" in name or ".env" in name or "__pycache__" in name for name in report["manifest"])


def test_bundle_rejects_run_escape_and_missing_inputs(tmp_path):
    with pytest.raises(ValueError, match="include-run"):
        build_bundle(tmp_path, "output/a.zip", ["../outside"])
    with pytest.raises(FileNotFoundError, match="frozen experiment input"):
        build_bundle(tmp_path, "output/a.zip", require_data=True)


def test_verify_rejects_traversal_and_unlisted_files(tmp_path):
    for bad in ("DeepLearningProject/../escape", "DeepLearningProject/unlisted.txt"):
        path = tmp_path / ("bad"+str(len(bad))+".zip")
        with zipfile.ZipFile(path,"w") as archive:
            archive.writestr("DeepLearningProject/file.txt", b"valid")
            archive.writestr("DeepLearningProject/bundle_manifest.json", json.dumps({"file.txt":hashlib.sha256(b"valid").hexdigest()}))
            archive.writestr(bad, b"bad")
        with pytest.raises(ValueError):
            verify_bundle(path)


def test_colab_import_preserves_source_and_backs_up_mutable_records(tmp_path):
    from scripts.import_final_results import import_results
    sender, recipient = tmp_path / "sender", tmp_path / "recipient"
    for folder in (sender, recipient):
        for name, content in (("src/package/code.py", b"source"),
                              ("configs/final/study.yaml", b"fixed input"),
                              ("data/processed/tinystories_10m_bpe4096/tokenizer.json", b"frozen")):
            path = folder / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
    completion = "artifacts/final/person1/completion.json"
    for folder, value in ((sender,"complete"),(recipient,"pending")):
        path = folder / completion
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(value)
    checkpoint = sender / "runs/final/final_v1/core_seed0/D1/attempt_1/last.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"saved weights")
    archive = sender / "output/return.zip"
    build_bundle(sender, archive, ["runs/final/final_v1"])
    report = import_results(archive, recipient)
    assert report["backed_up_mutable_records"] == 1
    assert (recipient / completion).read_text() == "complete"
    assert (recipient / "src/package/code.py").read_bytes() == b"source"
    assert (recipient / checkpoint.relative_to(sender)).read_bytes() == b"saved weights"
    assert next((recipient / "output/final_import_backups").rglob("completion.json")).read_text() == "pending"
    (recipient / "src/package/code.py").write_bytes(b"local modification")
    with pytest.raises(ValueError, match="source/input differs"):
        import_results(archive,recipient)


def test_files_only_handoff_restores_ignored_files_and_preserves_repo(tmp_path):
    from scripts.restore_final_handoff import restore
    sender, recipient = tmp_path / "sender", tmp_path / "recipient"
    data = "data/processed/tinystories_10m_bpe4096/"
    checkpoint = "runs/final/final_v1/core_seed0/D1/attempt_1/last.pt"
    for name in ("metadata.json", "tokenizer.json", "train.npy", "dev.npy", "test.npy"):
        path = sender / data / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"frozen input")
    for name in (checkpoint, "README.md", "src/package/code.py", "artifacts/final/notes.json"):
        path = sender / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"sender")
    artifacts = recipient / "artifacts/final"
    artifacts.mkdir(parents=True)
    (artifacts / "protocol.json").write_text(json.dumps({
        "data_identity": hashlib.sha256(b"frozen input").hexdigest()}))
    (artifacts / "run_registry.json").write_text(json.dumps({"runs": [{
        "run_id": "D1_seed0", "status": "complete",
        "checkpoints": {"endpoint": {"path": checkpoint, "sha256": hashlib.sha256(b"sender").hexdigest()}},
        "attempts": [str(Path(checkpoint).parent).replace("\\", "/")]}]}))
    (recipient / "README.md").write_text("GitHub documentation")
    archive = sender / "output/files.zip"
    build_bundle(sender, archive, ["runs/final/final_v1"], require_data=True, files_only=True)
    manifest = verify_bundle(archive)["manifest"]
    assert len(manifest) == 6
    assert all(name.startswith((data, "runs/final/")) for name in manifest)
    inventory = json.loads(archive.with_suffix(".json").read_text())
    assert inventory["sha256"] == hashlib.sha256(archive.read_bytes()).hexdigest()
    assert inventory["payload_files"] == 6
    result = restore(archive, recipient)
    assert result["restored_files"] == 6
    assert (recipient / "README.md").read_text() == "GitHub documentation"
    assert restore(archive, recipient)["restored_files"] == 0
    (recipient / checkpoint).write_bytes(b"local work")
    (recipient / data / "train.npy").unlink()
    with pytest.raises(FileExistsError, match="Conflicting local file"):
        restore(archive, recipient)
    assert not (recipient / data / "train.npy").exists()

    # The same restore command can selectively read the original full Colab ZIP.
    build_bundle(sender, sender / "output/full.zip", ["runs/final/final_v1"], require_data=True)
    (recipient / checkpoint).write_bytes(b"sender")
    restore(sender / "output/full.zip", recipient)
    assert (recipient / "README.md").read_text() == "GitHub documentation"
