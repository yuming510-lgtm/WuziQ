#!/usr/bin/env python3
"""Verify a V7.3 zip's manifest and restore it into a fresh empty directory."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
import sys
import tempfile
import zipfile


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    archive_path = Path(sys.argv[1]).resolve()
    with zipfile.ZipFile(archive_path) as archive:
        bad = archive.testzip()
        if bad:
            raise ValueError(f"corrupt member: {bad}")
        names = set(archive.namelist())
        manifest_name = next((name for name in ("V7_3_SNAPSHOT_MANIFEST.json", "V7_3_INPUTS_MANIFEST.json") if name in names), None)
        if manifest_name is None:
            raise ValueError("V7.3 recovery manifest is missing")
        manifest = json.loads(archive.read(manifest_name))
        entries = manifest.get("files", [])
        if not entries:
            raise ValueError("manifest has no files")
        with tempfile.TemporaryDirectory(prefix="v73_empty_restore_") as temp:
            target = Path(temp)
            for entry in entries:
                relative = PurePosixPath(entry["path"])
                if relative.is_absolute() or ".." in relative.parts:
                    raise ValueError(f"unsafe path in manifest: {relative}")
                member = relative.as_posix()
                if member not in names:
                    raise ValueError(f"manifest member missing from zip: {member}")
                output = target.joinpath(*relative.parts)
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_bytes(archive.read(member))
                if sha256(output) != entry["sha256"] or output.stat().st_size != int(entry["bytes"]):
                    raise ValueError(f"restored file failed integrity check: {member}")
            restored = sum(path.is_file() for path in target.rglob("*"))
        if restored != len(entries):
            raise ValueError(f"restore file count mismatch: {restored} != {len(entries)}")
    print(json.dumps({"ok": True, "archive": str(archive_path), "sha256": sha256(archive_path),
                      "restored_files": restored, "manifest_type": manifest_name}, sort_keys=True))


if __name__ == "__main__":
    main()
