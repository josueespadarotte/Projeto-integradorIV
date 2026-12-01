import json

from eval import eval_rag


def test_eval_dataset_hash_matches_csv():
    sha = eval_rag.verify_dataset_hash()
    assert sha == eval_rag.EXPECTED_CSV_SHA256


def test_eval_offline_harness_passes_all_cases(tmp_path):
    rc = eval_rag.main(
        [
            "--retrieval-only",
            "--output-dir",
            str(tmp_path),
        ]
    )
    assert rc == 0
    assert (tmp_path / "results.json").exists()
    assert (tmp_path / "results.csv").exists()
    assert (tmp_path / "report.md").exists()

    payload = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    summary = payload["summary"]
    assert summary["mode"] == "retrieval_and_guardrails_offline"
    assert summary["total_cases"] == 20
    assert summary["execution_error_rate"] == 0.0
    assert summary["relevance_avg"] == 1.0
    assert summary["source_coverage_rate"] == 1.0
    assert summary["numeric_divergence_rate"] == 0.0
    assert summary["robustness_pass_rate"] == 1.0
