from __future__ import annotations

import json
from pathlib import Path
import random

import numpy as np
import torch

from src.research.alphazero_g.v7_4_e3_network import (
    ARTIFACT, E3PolicyValueNet, ResNetPolicyValue, _checkpoint_payload,
    make_model, parameter_count, validate_training_checkpoint, write_registration,
)


def test_cnn_and_resnet_share_policy_value_contract() -> None:
    cnn = E3PolicyValueNet(9, "N1_CNN", seed=740401)
    resnet = E3PolicyValueNet(9, "N2_ResNet", seed=740401)
    states = np.zeros((3, 4, 9, 9), dtype=np.float32)
    for model in (cnn, resnet):
        policy, value = model.policy_value(states)
        assert policy.shape == (3, 81)
        assert value.shape == (3, 1)
        np.testing.assert_allclose(policy.sum(axis=1), np.ones(3), atol=1e-5)
        assert np.all(np.isfinite(value))
        assert np.all(np.abs(value) <= 1)
    assert parameter_count(resnet) > parameter_count(cnn)


def test_resnet_has_registered_depth_and_channels() -> None:
    model = ResNetPolicyValue(9)
    assert model.stem.in_channels == 4
    assert model.stem.out_channels == 64
    assert len(model.blocks) == 3
    assert all(block.conv1.in_channels == block.conv1.out_channels == 64 for block in model.blocks)
    assert all(block.conv2.in_channels == block.conv2.out_channels == 64 for block in model.blocks)


def test_checkpoint_restores_architecture_optimizer_replay_and_rng(tmp_path: Path) -> None:
    write_registration(tmp_path)
    model = make_model("N2_ResNet")
    random.seed(1)
    np.random.seed(1)
    torch.manual_seed(1)
    config = json.loads((tmp_path / ARTIFACT / "config/experiment.json").read_text())
    payload = _checkpoint_payload(model, "N2_ResNet", config["config_sha256"],
                                  0, 0, 0, 1.0, __import__("collections").deque(maxlen=10_000),
                                  0.0, {})
    path = tmp_path / ARTIFACT / "checkpoints/N2_ResNet/training_state.pt"
    path.parent.mkdir(parents=True)
    torch.save(payload, path)
    result = validate_training_checkpoint(path, arm="N2_ResNet", expected_games=0, root=tmp_path)
    assert result["valid"] is True
    assert result["optimizer_updates"] == 0
    assert result["replay_rows"] == 0


def test_checkpoint_accepts_reference_replay_warmup_without_optimizer_steps(tmp_path: Path) -> None:
    write_registration(tmp_path)
    arm = "N2_ResNet"
    model = make_model(arm)
    config = json.loads((tmp_path / ARTIFACT / "config/experiment.json").read_text())
    payload = _checkpoint_payload(model, arm, config["config_sha256"],
                                  2, 59, 0, 1.0, __import__("collections").deque(maxlen=10_000),
                                  1.0, {})
    checkpoint = tmp_path / ARTIFACT / f"checkpoints/{arm}/training_state.pt"
    checkpoint.parent.mkdir(parents=True)
    torch.save(payload, checkpoint)
    metrics = tmp_path / ARTIFACT / f"results/training/{arm}.jsonl"
    metrics.parent.mkdir(parents=True)
    metrics.write_text("".join(json.dumps({
        "game_id": f"{arm}-game-{index:05d}", "optimizer_updates": 0,
    }) + "\n" for index in range(2)))

    result = validate_training_checkpoint(checkpoint, arm=arm, expected_games=2, root=tmp_path)
    assert result["valid"] is True
    assert result["games"] == 2
    assert result["optimizer_updates"] == 0
