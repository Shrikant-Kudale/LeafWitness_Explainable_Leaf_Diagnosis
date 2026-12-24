"""Cross-stage invariants. Each one guards a silent-failure mode from the playbook's anti-pattern list."""
import ast
import json
from pathlib import Path

import numpy as np
import pytest

from configs.settings import ROOT, load_settings, thresholds

CORE = ROOT / "src/leafwitness/core"
MODEL = ROOT / "frontend/public/model/leafnet.onnx"


@pytest.mark.parametrize("path", CORE.glob("*.py"))
def test_core_stays_pure(path):
    allowed = {"math", "re", "collections", "numpy"}
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            assert {a.name.split(".")[0] for a in node.names} <= allowed
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            assert node.module.split(".")[0] in allowed


def test_every_class_has_notes():
    classes = json.loads((ROOT / "data/classes.json").read_text())
    covered = {n["class"] for n in json.loads((ROOT / "data/knowledge.json").read_text())}
    assert covered == set(classes) and len(classes) == 38


def test_no_leaf_group_crosses_splits():
    s = json.loads((ROOT / "models/split.json").read_text())
    groups = {k: {i["group"] for i in s[k]} for k in ("train", "val", "test")}
    assert not groups["train"] & groups["val"] and not groups["train"] & groups["test"] and not groups["val"] & groups["test"]


def test_frontend_config_matches_backend():
    cfg = json.loads((ROOT / "frontend/src/generated/config.json").read_text())
    assert cfg["thresholds"] == thresholds()
    assert cfg["classes"] == json.loads((ROOT / "data/classes.json").read_text())


def test_env_example_lists_exactly_what_settings_reads():
    source = (ROOT / "configs/settings.py").read_text()
    listed = {l.split("=")[0].strip("# ") for l in (ROOT / ".env.example").read_text().splitlines() if "=" in l}
    frontend_only = {"VITE_API_URL", "API_PROXY_TARGET"}
    for name in listed - frontend_only:
        assert f'"{name}"' in source, name
    import re
    assert set(re.findall(r'(?:getenv|_csv)\("([A-Z_]+)"', source)) - {"VERCEL"} <= listed


def test_timeout_above_15s_refuses_to_start(monkeypatch):
    monkeypatch.setenv("LLM_TIMEOUT_S", "30")
    with pytest.raises(RuntimeError, match="LLM_TIMEOUT_S"):
        load_settings()


@pytest.mark.skipif(not MODEL.exists(), reason="model not exported")
def test_shipped_model_matches_its_classes_and_reads_the_samples():
    from PIL import Image

    from api._deps import diagnosis_service
    samples = json.loads((ROOT / "frontend/public/samples/manifest.json").read_text())
    lab = [s for s in samples if "(lab)" in s["title"]]
    hits = sum(diagnosis_service().diagnose(np.asarray(Image.open(ROOT / f"frontend/public{s['file']}").convert("RGB")))
               .top[0].class_name == s["class_name"] for s in lab)
    assert hits >= len(lab) - 1


@pytest.mark.skipif(not MODEL.exists(), reason="model not exported")
def test_blank_image_is_rejected():
    from api._deps import diagnosis_service
    assert diagnosis_service().diagnose(np.zeros((256, 256, 3), dtype=np.uint8)).status == "rejected"
