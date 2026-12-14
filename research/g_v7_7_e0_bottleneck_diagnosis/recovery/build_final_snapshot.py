"""Package a self-contained, hash-manifested V7.7 E0 recovery snapshot."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[3]
ART = ROOT / "research/g_v7_7_e0_bottleneck_diagnosis"
BRANCH = "research/alphazero-g-v7-7-e0-bottleneck-diagnosis"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="/tmp/V7.7_E0_final_recovery.zip")
    args = parser.parse_args()
    progress = {
        "experiment_id": "WuziQ-V7.7-E0-bottleneck-diagnosis",
        "phase": "complete",
        "completed_tactical_positions": 500,
        "d2_rows": 2000,
        "d3_raw_rows": 1000,
        "d3_legal_prior_ablation_rows": 300,
        "d4_c_loss_games_analyzed_and_replayed": 110,
        "d5_selfplay_games_in_inventory": 30000,
        "d5_sampled_games_archived_and_replayed": 1000,
        "d6_audit_items": 13,
        "training": False,
        "weights_modified": False,
    }
    (ART / "recovery/progress.json").write_text(
        json.dumps(progress, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    paths = set()
    for path in ART.rglob("*"):
        if path.is_file() and path.name != "snapshot_0500_manifest.json" and path.suffix != ".zip":
            paths.add(path)
    paths.update({
        ROOT / "src/research/alphazero_g/v7_7_e0_diagnosis.py",
        ROOT / "src/research/alphazero_g/v7_7_e0_report.py",
        ROOT / "src/research/alphazero_g/v7_7_e0_validate.py",
        ROOT / "src/research/alphazero_g/v5_reference.py",
        ROOT / "src/research/alphazero_g/v5_training.py",
        ROOT / "src/research/alphazero_g/v6_9_training.py",
        ROOT / "tests/test_alphazero_g_v7_7_e0.py",
        ROOT / "third_party/AlphaZero_Gomoku/game.py",
        ROOT / "third_party/AlphaZero_Gomoku/mcts_alphaZero.py",
        ROOT / "third_party/AlphaZero_Gomoku/policy_value_net_pytorch.py",
        ROOT / "research/g_v6_8/models/G5000.pt",
        ROOT / "research/g_v6_8/models/G12000.pt",
        ROOT / "research/g_v7_1/models/G30000.pt",
        ROOT / "research/g_v7_1/models/G50000.pt",
    })
    missing = sorted(str(p.relative_to(ROOT)) for p in paths if not p.is_file())
    if missing:
        raise FileNotFoundError("snapshot inputs missing: " + ", ".join(missing))
    ordered = sorted(paths, key=lambda p: p.relative_to(ROOT).as_posix())
    inventory = [{"path": p.relative_to(ROOT).as_posix(), "bytes": p.stat().st_size, "sha256": sha(p)}
                 for p in ordered]
    try:
        base_commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        base_commit = "unknown"
    manifest = {
        "snapshot_id": "V7.7_E0_final_0500",
        "experiment_id": "WuziQ-V7.7-E0-bottleneck-diagnosis",
        "branch": BRANCH,
        "base_commit_at_packaging": base_commit,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "phase": "complete",
        "inventory_file_count": len(inventory),
        "inventory_bytes": sum(item["bytes"] for item in inventory),
        "inventory_sha256": hashlib.sha256(json.dumps(inventory, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "training": False,
        "weights_modified": False,
        "files": inventory,
    }
    manifest_path = ART / "recovery/snapshot_0500_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in ordered:
            archive.write(path, path.relative_to(ROOT).as_posix())
        archive.write(manifest_path, manifest_path.relative_to(ROOT).as_posix())
    with zipfile.ZipFile(output) as archive:
        bad = archive.testzip()
        if bad:
            raise RuntimeError(f"ZIP CRC failure: {bad}")
    print(json.dumps({"archive": str(output), "bytes": output.stat().st_size, "sha256": sha(output),
                      "inventory_file_count": len(inventory), "inventory_bytes": manifest["inventory_bytes"],
                      "base_commit_at_packaging": base_commit}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
