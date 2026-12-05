"""Build and validate portable V7.4 E3 Drive recovery archives."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import tempfile
import zipfile
from typing import Any

from . import v7_4_e3_network as training
from . import v7_4_e3_evaluation as evaluation


def _sha(path: Path) -> str:
    return training.sha_file(path)


def _safe_name(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def _paths_for_training(root: Path, arm: str, label: str) -> list[Path]:
    state = root / training.ARTIFACT / "checkpoints" / arm / "training_state.pt"
    if not state.is_file():
        raise FileNotFoundError(f"no current complete checkpoint for {arm}")
    progress = root / training.ARTIFACT / "results" / f"{arm}_progress.json"
    files = [
        root / training.ARTIFACT / "config/experiment.json",
        root / training.ARTIFACT / "config/registration.json",
        root / training.ARTIFACT / "results/preflight.json",
        state,
        progress,
        root / "src/research/alphazero_g/v7_4_e3_network.py",
        root / "src/research/alphazero_g/v7_4_e3_evaluation.py",
        root / "src/research/alphazero_g/v7_4_e3_snapshot.py",
        root / "src/research/alphazero_g/v5_reference.py",
        root / "src/research/alphazero_g/v5_training.py",
        root / "src/research/alphazero_g/v6_8_tournament.py",
        root / "third_party/AlphaZero_Gomoku/policy_value_net_pytorch.py",
        root / "third_party/AlphaZero_Gomoku/mcts_alphaZero.py",
        root / "third_party/AlphaZero_Gomoku/game.py",
    ]
    log = root / training.ARTIFACT / "results/training" / f"{arm}.jsonl"
    if log.is_file():
        files.append(log)
    if progress.exists():
        row = json.loads(progress.read_text(encoding="utf-8"))
        completed_games = int(row.get("games_completed", -1))
        payload = __import__("torch").load(state, map_location="cpu", weights_only=False)
        checkpoint_games = int(payload.get("game_count", -2))
        if completed_games < checkpoint_games:
            raise ValueError("training progress is behind the complete checkpoint")
        # Preserve complete raw games after the last optimizer checkpoint. On
        # restore, the training loop consumes these samples in order to reproduce
        # updates without generating/counting the games a second time.
        raw_dir = root / training.ARTIFACT / "raw/selfplay" / arm
        for index in range(checkpoint_games, completed_games):
            game_id = f"{arm}-game-{index:05d}"
            for raw_path in (raw_dir / f"{game_id}.json", raw_dir / f"{game_id}.npz"):
                if not raw_path.is_file():
                    raise ValueError(f"pending game {game_id} is not fully durable for snapshot")
                files.append(raw_path)
    return [path for path in files if path.is_file()]


def _paths_for_eval(root: Path, *, final: bool) -> list[Path]:
    artifact = root / evaluation.ARTIFACT
    names = [
        artifact / "config/experiment.json",
        artifact / "config/registration.json",
        artifact / "config/opening_schedule.json",
        artifact / "config/model_manifest.json",
        artifact / "results/evaluation_progress.json",
        root / "src/research/alphazero_g/v7_4_e3_network.py",
        root / "src/research/alphazero_g/v7_4_e3_evaluation.py",
        root / "src/research/alphazero_g/v7_4_e3_snapshot.py",
    ]
    model_manifest = artifact / "config/model_manifest.json"
    if model_manifest.is_file():
        for item in json.loads(model_manifest.read_text(encoding="utf-8"))["models"]:
            names.append(root / item["path"])
    games_dir = artifact / "results/games"
    if games_dir.exists():
        names.extend(sorted(games_dir.glob("*.json")))
    for optional in (artifact / "results/audit.json", artifact / "results/scores.csv",
                     artifact / "results/paired_network_deltas.json", artifact / "REPORT.md"):
        if optional.is_file():
            names.append(optional)
    if final:
        names.extend(sorted((artifact / "charts").glob("*.png")))
        names.extend(sorted((artifact / "results/summaries").glob("*.json")))
    return list(dict.fromkeys(path for path in names if path.is_file()))


def create_archive(root: str | Path, *, phase: str, label: str,
                   output: str | Path | None = None) -> dict[str, Any]:
    root = Path(root).resolve()
    if phase not in {"train", "eval"}:
        raise ValueError("phase must be train or eval")
    if phase == "train":
        if ":" not in label:
            raise ValueError("training label should be ARM:GAMES[:milestone|rolling]")
        parts = label.split(":")
        arm, games = parts[0], int(parts[1])
        kind = parts[2] if len(parts) > 2 else ("milestone" if games in training.CHECKPOINT_GAMES else "rolling")
        candidate = root / training.ARTIFACT / "checkpoints" / arm / "training_state.pt"
        payload = __import__("torch").load(candidate, map_location="cpu", weights_only=False)
        if int(payload.get("game_count", -1)) != games:
            raise ValueError(f"requested snapshot G{games} but current checkpoint is G{payload.get('game_count')}")
        files = _paths_for_training(root, arm, label)
        archive_kind = f"training-{kind}"
    else:
        arm, games, kind = "eval", 0, "rolling"
        final = label.startswith("final-")
        files = _paths_for_eval(root, final=final)
        archive_kind = "evaluation-final" if final else "evaluation-rolling"
    output = Path(output) if output else root / training.ARTIFACT / "recovery" / f"{label.replace(':','-')}.zip"
    if not output.is_absolute():
        output = root / output
    output.parent.mkdir(parents=True, exist_ok=True)
    entry_manifest = [{"path": _safe_name(path, root), "sha256": _sha(path), "bytes": path.stat().st_size}
                      for path in files]
    snapshot_manifest = {
        "format_version": 1, "experiment_id": training.EXPERIMENT_ID,
        "phase": archive_kind, "label": label, "arm": arm,
        "games_completed": games if phase == "train" else None,
        "git_branch": training.BRANCH,
        "git_code_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True).stdout.strip(),
        "git_base_training_commit": training.BASE_TRAINING_COMMIT,
        "git_base_evaluation_commit": training.BASE_EVALUATION_COMMIT,
        "config_sha256": training.load_config(root)["config_sha256"],
        "files": entry_manifest,
    }
    temp = output.with_suffix(output.suffix + ".tmp")
    with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in files:
            archive.write(path, arcname=_safe_name(path, root))
        archive.writestr("snapshot_manifest.json", json.dumps(snapshot_manifest, ensure_ascii=False, sort_keys=True, indent=2))
        archive.writestr("RESTORE.md", "解压后按 config/experiment.json 与 snapshot_manifest.json 校验；训练快照包含完整 Adam、回放池及 RNG 状态。训练入口：python -m src.research.alphazero_g.v7_4_e3_network train --arm ARM --stop-games TARGET。评测入口：python -m src.research.alphazero_g.v7_4_e3_evaluation eval --max-new-games 40。\n")
    temp.replace(output)
    return {"path": str(output), "sha256": _sha(output), "bytes": output.stat().st_size,
            "phase": archive_kind, "label": label, "included_files": len(files)}


def restore_check(archive_path: str | Path, destination: str | Path) -> dict[str, Any]:
    archive_path = Path(archive_path).resolve()
    destination = Path(destination).resolve()
    if destination.exists() and any(destination.iterdir()):
        raise ValueError("recovery destination must be empty")
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as archive:
        names = archive.namelist()
        for name in names:
            posix = PurePosixPath(name)
            if posix.is_absolute() or ".." in posix.parts:
                raise ValueError("archive contains an unsafe path")
        archive.extractall(destination)
    manifest = json.loads((destination / "snapshot_manifest.json").read_text(encoding="utf-8"))
    for item in manifest["files"]:
        path = destination / item["path"]
        if not path.is_file() or _sha(path) != item["sha256"] or path.stat().st_size != item["bytes"]:
            raise ValueError(f"recovered entry failed SHA/size verification: {item['path']}")
    if manifest["phase"].startswith("training"):
        arm = str(manifest["arm"])
        state = destination / training.ARTIFACT / "checkpoints" / arm / "training_state.pt"
        validation = training.validate_training_checkpoint(state, arm=arm,
                                                          expected_games=int(manifest["games_completed"]),
                                                          root=destination)
    else:
        validation = {"recovered_games": len(list((destination / evaluation.ARTIFACT / "results/games").glob("*.json"))) if (destination / evaluation.ARTIFACT / "results/games").exists() else 0}
    return {"valid": True, "archive_sha256": _sha(archive_path), "destination": str(destination),
            "manifest": manifest, "validation": validation}


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    create = sub.add_parser("create")
    create.add_argument("--phase", choices=("train", "eval"), required=True)
    create.add_argument("--label", required=True)
    create.add_argument("--root", default=str(training.ROOT))
    create.add_argument("--output")
    restore = sub.add_parser("restore-check")
    restore.add_argument("archive")
    restore.add_argument("destination")
    args = parser.parse_args()
    if args.command == "create":
        result = create_archive(args.root, phase=args.phase, label=args.label, output=args.output)
    else:
        result = restore_check(args.archive, args.destination)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
