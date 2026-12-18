"""Frontend static asset & Node.js logic verification tests."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from neural_scope.engine import DemoMoEInferenceEngine
from neural_scope.server import create_app


TESTS_DIR = Path(__file__).resolve().parent


def test_frontend_static_markup_and_css_alignment():
    app = create_app(DemoMoEInferenceEngine())
    client = TestClient(app)

    html = client.get("/").text
    assert 'id="layer-rail-viewport"' in html
    assert 'id="layer-rail-track"' in html
    assert 'id="hide-sink-wrap"' in html
    assert 'id="hide-sink-label"' in html
    assert 'id="head-strip-wrap"' in html
    assert 'id="topology-group"' in html
    assert 'id="btn-brush-toggle"' in html
    assert 'id="brush-toolbar"' in html
    assert 'id="btn-auto-orbit"' in html
    assert 'id="steer-active-pill"' in html
    assert 'id="btn-models"' in html
    assert 'id="btn-sae-modal"' in html
    assert 'id="btn-source-sae"' in html
    assert 'id="sae-canvas"' in html
    assert 'id="sae-display-group"' in html
    assert 'id="sae-telemetry-box"' in html
    assert 'id="sae-modal-backdrop"' in html
    assert 'id="sae-presets-grid"' in html
    assert 'id="custom-sae-form"' in html
    assert 'id="model-modal-backdrop"' in html
    assert 'id="model-presets-grid"' in html
    assert 'id="custom-model-form"' in html
    assert "SAE Features</span>" in html
    assert "NEXT-TOKEN PROBS" in html
    assert "moe-pathways-toggle" not in html
    assert "moe-pathways-wrap" not in html

    css = client.get("/static/styles.css").text
    assert ".layer-rail-viewport" in css
    assert ".layer-rail-track" in css
    assert ".layer-rail.lens-aligned" in css
    assert "padding-bottom: 58px;" in css
    assert ".layer-row-bar.dense-layer" in css
    assert ".seg-btn.pending" in css
    assert ".logit-tag.tag-sampled" in css
    assert ".brush-toolbar" in css
    assert ".steer-active-pill" in css
    assert ".btn-models" in css
    assert ".btn-sae" in css
    assert ".sae-telemetry-box" in css
    assert ".sae-concept-row" in css
    assert ".sae-steer-btn" in css
    assert ".modal-backdrop" in css
    assert ".model-preset-card" in css


def test_frontend_node_suite():
    node = shutil.which("node")
    if node is None:
        pytest.skip("node executable not available on PATH")

    test_file = TESTS_DIR / "test_frontend.mjs"
    proc = subprocess.run(
        [node, "--test", str(test_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Frontend JS test suite failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
