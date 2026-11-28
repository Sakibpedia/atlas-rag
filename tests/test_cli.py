import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(ROOT)
    return subprocess.run(
        [sys.executable, "-m", "atlas_rag.cli", *args],
        cwd=ROOT,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )


def test_version():
    result = run_cli("--version")
    assert result.returncode == 0
    assert "0.1.0" in result.stdout


def test_build_creates_index(tmp_path):
    out = tmp_path / "index"
    result = run_cli("build", "--out", str(out), "--components", "8", "--merges", "32")
    assert result.returncode == 0, result.stderr
    assert (out / "meta.json").exists()
    assert (out / "arrays.npz").exists()
    assert "Built index" in result.stdout


def test_query_json(tmp_path):
    out = tmp_path / "index"
    assert run_cli("build", "--out", str(out), "--components", "8").returncode == 0
    result = run_cli("query", "How does BM25 rank documents?", "--index", str(out), "--json")
    assert result.returncode == 0, result.stderr
    findings = json.loads(result.stdout)
    assert findings and "id" in findings[0]


def test_agent_query_json(tmp_path):
    out = tmp_path / "index"
    assert run_cli("build", "--out", str(out), "--components", "8").returncode == 0
    result = run_cli(
        "query", "How does reciprocal rank fusion work?",
        "--index", str(out), "--mode", "agent", "--json", "--show-trace",
    )
    assert result.returncode == 0, result.stderr
    data = json.loads(result.stdout)
    assert data["citations"]
    assert not data["abstained"]
    assert data["trace"]


def test_eval_json_and_compare():
    result = run_cli("eval", "--json")
    assert result.returncode == 0, result.stderr
    reports = json.loads(result.stdout)
    assert "agent" in reports
    table = run_cli("compare")
    assert table.returncode == 0
    assert "| Strategy |" in table.stdout


def test_demo():
    result = run_cli("demo")
    assert result.returncode == 0, result.stderr
    assert "Grounded answer" in result.stdout
    assert "Trace:" in result.stdout


def test_missing_index_falls_back_to_bundled_corpus():
    result = run_cli("query", "attention", "--index", "does-not-exist")
    assert result.returncode == 0
    assert "doc-" in result.stdout
