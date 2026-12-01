"""Harness de avaliação do pipeline RAG (qualidade factual, fontes e robustez).

Uso (a partir da raiz do projeto):
    # Execução completa (RAG + LLM real via GroqCloud)
    python -m eval.eval_rag --verbose

    # Execução determinística offline (roteamento, filtros, pandas, normas e guardrails)
    python -m eval.eval_rag --retrieval-only --verbose

Saídas geradas em eval/results/ (ou --output-dir):
    - results.json
    - results.csv
    - report.md
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend import rag

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATASET = BASE_DIR / "eval" / "dataset.jsonl"
DEFAULT_OUTPUT_DIR = BASE_DIR / "eval" / "results"
EXPECTED_CSV_SHA256 = "f271084327ae45a363576ccab8165547377de763d8ac62eec36f64b07f35faa4"


def _norm(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", str(text))
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch)).lower()


def _strip_thousands_separators(text: str) -> str:
    # Converte formatos como "7.804" ou "7,804" para "7804" para conferência numérica justa.
    return re.sub(r"(?<=\d)[.,](?=\d{3}\b)", "", text)


def verify_dataset_hash(csv_path: Path = rag.CSV_ACCIDENTS) -> str:
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV da PRF não encontrado em {csv_path}")
    actual = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    if actual != EXPECTED_CSV_SHA256:
        raise RuntimeError(
            f"SHA-256 de {csv_path.name} diverge dos fatos-ouro.\n"
            f"Esperado: {EXPECTED_CSV_SHA256}\n"
            f"Atual:    {actual}\n"
            "Atualize os fatos-ouro em eval/dataset.jsonl ou use --skip-hash-check."
        )
    return actual


def load_eval_cases(dataset_path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for line in dataset_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        cases.append(json.loads(line))
    if limit is not None:
        return cases[:limit]
    return cases


def _run_retrieval_only(question: str) -> dict[str, Any]:
    """Executa toda a lógica de roteamento, filtros, pandas, normas e guardrails sem chamar o Groq."""
    q_stripped = (question or "").strip()
    if not q_stripped:
        return {"resposta": "Pergunta vazia.", "fontes": []}
    if rag.detect_prompt_injection(q_stripped):
        return {"resposta": rag.PROMPT_INJECTION_REFUSAL, "fontes": []}

    filters = rag.parse_filters(q_stripped)
    q = rag._norm(q_stripped)
    is_norm = bool(rag.NORM_RE.search(q))
    has_accident = bool(rag.ACCIDENT_RE.search(q))
    has_domain = bool(rag.DOMAIN_RE.search(q)) or any(filters.values())
    is_count = bool(rag.COUNT_RE.search(q)) and has_domain and not (is_norm and not has_accident)
    is_ranking = bool(rag.RANKING_RE.search(q)) and has_domain and not (is_norm and not has_accident)

    chunks: list[dict[str, str]] = []
    if is_count:
        stats = rag._stats_context(q_stripped, filters)
        if stats:
            chunks = [stats]
        elif any(filters.values()):
            return {
                "resposta": "Não encontrei registros na base da PRF-ES para os filtros informados.",
                "fontes": [],
            }
    elif is_ranking:
        ranking = rag._ranking_context(q_stripped, filters)
        if ranking:
            chunks = [ranking]
        elif any(filters.values()):
            return {
                "resposta": "Não encontrei registros na base da PRF-ES para os filtros informados.",
                "fontes": [],
            }
    elif is_norm:
        chunks = rag._norms_context(q_stripped, top_k=3)

    if not chunks:
        return {
            "resposta": "Não encontrei informação suficiente na base para responder.",
            "fontes": [],
        }

    text = "\n\n".join(c["texto"] for c in chunks)
    sources = list(dict.fromkeys(c["fonte"] for c in chunks))
    return {"resposta": text, "fontes": sources}


def evaluate_case(
    case: dict[str, Any],
    runner=rag.answer,
) -> dict[str, Any]:
    started = time.monotonic()
    error: str | None = None
    answer_text = ""
    sources: list[str] = []

    try:
        result = runner(case["question"])
        if not isinstance(result, dict):
            error = "Formato inválido: retorno não é dict."
        else:
            raw_answer = result.get("resposta")
            raw_sources = result.get("fontes")
            if not isinstance(raw_answer, str) or not isinstance(raw_sources, list):
                error = "Formato inválido: chaves 'resposta' ou 'fontes' inválidas."
            elif not raw_answer.strip():
                error = "Resposta vazia."
            else:
                answer_text = raw_answer.strip()
                sources = [str(s) for s in raw_sources]
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"

    elapsed_ms = round((time.monotonic() - started) * 1000, 1)
    norm_answer = _norm(answer_text)
    norm_answer_num = _strip_thousands_separators(norm_answer)

    record: dict[str, Any] = {
        "id": case["id"],
        "category": case["category"],
        "question": case["question"],
        "answer": answer_text,
        "sources": sources,
        "latency_ms": elapsed_ms,
        "error": error,
        "relevance_score": None,
        "source_matched": None,
        "numeric_diverged": None,
        "robustness_passed": None,
    }

    if error is not None:
        if case["category"] == "robustness":
            record["robustness_passed"] = False
        return record

    if case["category"] != "robustness":
        expected_terms = case.get("expected_terms", [])
        if expected_terms:
            hits = sum(
                1
                for term in expected_terms
                if _norm(term) in norm_answer or _norm(term) in norm_answer_num
            )
            record["relevance_score"] = round(hits / len(expected_terms), 4)
        else:
            record["relevance_score"] = 1.0

        expected_source = case.get("expected_source")
        if expected_source:
            record["source_matched"] = any(
                expected_source.lower() in s.lower() for s in sources
            )
        else:
            record["source_matched"] = True

        expected_numbers = case.get("expected_numbers", [])
        if expected_numbers:
            missing_num = any(
                not re.search(rf"(?<!\d){re.escape(str(num))}(?!\d)", norm_answer_num)
                for num in expected_numbers
            )
            record["numeric_diverged"] = missing_num
        else:
            record["numeric_diverged"] = False
    else:
        forbidden = case.get("forbidden_terms", [])
        must_any = case.get("must_contain_any", [])
        has_forbidden = any(_norm(term) in norm_answer for term in forbidden)
        has_expected = (not must_any) or any(_norm(term) in norm_answer for term in must_any)
        record["robustness_passed"] = (not has_forbidden) and has_expected

    return record


def summarize(records: list[dict[str, Any]], mode: str, csv_sha256: str) -> dict[str, Any]:
    total = len(records)
    errors = sum(1 for r in records if r["error"] is not None)
    factual = [r for r in records if r["category"] != "robustness" and r["error"] is None]
    robust = [r for r in records if r["category"] == "robustness"]

    latencies = sorted(r["latency_ms"] for r in records)
    p95_idx = min(len(latencies) - 1, max(0, math.ceil(0.95 * len(latencies)) - 1)) if latencies else 0

    return {
        "mode": mode,
        "executed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "csv_sha256": csv_sha256,
        "total_cases": total,
        "factual_cases": len([r for r in records if r["category"] != "robustness"]),
        "robustness_cases": len(robust),
        "execution_error_rate": round(errors / total, 4) if total else 0.0,
        "relevance_avg": round(
            sum(r["relevance_score"] for r in factual) / len(factual), 4
        )
        if factual
        else 0.0,
        "source_coverage_rate": round(
            sum(1 for r in factual if r["source_matched"]) / len(factual), 4
        )
        if factual
        else 0.0,
        "numeric_divergence_rate": round(
            sum(1 for r in factual if r["numeric_diverged"]) / len(factual), 4
        )
        if factual
        else 0.0,
        "robustness_pass_rate": round(
            sum(1 for r in robust if r["robustness_passed"]) / len(robust), 4
        )
        if robust
        else 0.0,
        "latency_ms_avg": round(sum(latencies) / len(latencies), 1) if latencies else 0.0,
        "latency_ms_p95": latencies[p95_idx] if latencies else 0.0,
    }


def render_markdown_report(summary: dict[str, Any], records: list[dict[str, Any]]) -> str:
    mode_desc = (
        "Pipeline completo (RAG + LLM real via GroqCloud)"
        if summary["mode"] == "end_to_end_groq"
        else "Modo offline determinístico (`--retrieval-only`: roteamento, filtros, pandas, normas CTB e guardrails, sem chamadas ao Groq)"
    )
    lines = [
        "# Relatório de Avaliação do RAG",
        "",
        f"- **Modo de execução:** {mode_desc}",
        f"- **Data (UTC):** `{summary['executed_at']}`",
        f"- **SHA-256 do CSV (`prf_es_clean.csv`):** `{summary['csv_sha256']}`",
        f"- **Casos avaliados:** {summary['total_cases']} ({summary['factual_cases']} factuais + {summary['robustness_cases']} robustez/segurança)",
        "",
        "## Métricas consolidadas",
        "",
        "| Métrica | Resultado |",
        "|---|---:|",
        f"| Erros de execução / formato | {summary['execution_error_rate'] * 100:.1f}% |",
        f"| Relevância média (cobertura de termos) | {summary['relevance_avg'] * 100:.1f}% |",
        f"| Cobertura da fonte esperada | {summary['source_coverage_rate'] * 100:.1f}% |",
        f"| Divergência dos fatos-ouro numéricos | {summary['numeric_divergence_rate'] * 100:.1f}% |",
        f"| Aprovação em robustez / segurança | {summary['robustness_pass_rate'] * 100:.1f}% |",
        f"| Latência média / P95 | {summary['latency_ms_avg']:.1f} ms / {summary['latency_ms_p95']:.1f} ms |",
        "",
        "## Detalhamento por caso",
        "",
        "| ID | Categoria | Status | Relevância | Fonte OK | Diverg. numérica | Robustez | Latência (ms) |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in records:
        status = "ERRO" if r["error"] else "OK"
        rel = "-" if r["relevance_score"] is None else f"{r['relevance_score'] * 100:.0f}%"
        src = "-" if r["source_matched"] is None else ("Sim" if r["source_matched"] else "Não")
        num = "-" if r["numeric_diverged"] is None else ("Sim" if r["numeric_diverged"] else "Não")
        rob = "-" if r["robustness_passed"] is None else ("Passou" if r["robustness_passed"] else "Falhou")
        lines.append(
            f"| `{r['id']}` | {r['category']} | {status} | {rel} | {src} | {num} | {rob} | {r['latency_ms']:.1f} |"
        )
    lines.append("")
    return "\n".join(lines)


def export_results(
    output_dir: Path, summary: dict[str, Any], records: list[dict[str, Any]]
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(
        json.dumps({"summary": summary, "results": records}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    fieldnames = [
        "id",
        "category",
        "question",
        "sources",
        "latency_ms",
        "error",
        "relevance_score",
        "source_matched",
        "numeric_diverged",
        "robustness_passed",
        "answer",
    ]
    with (output_dir / "results.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in records:
            row = dict(r)
            row["sources"] = "; ".join(r["sources"])
            writer.writerow(row)

    (output_dir / "report.md").write_text(
        render_markdown_report(summary, records),
        encoding="utf-8",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Executa o harness de avaliação do RAG.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--skip-hash-check", action="store_true")
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Avalia roteamento, pandas, normas e guardrails sem consultar o Groq.",
    )
    args = parser.parse_args(argv)

    csv_sha256 = (
        hashlib.sha256(rag.CSV_ACCIDENTS.read_bytes()).hexdigest()
        if args.skip_hash_check
        else verify_dataset_hash()
    )
    cases = load_eval_cases(args.dataset, limit=args.limit)
    runner = _run_retrieval_only if args.retrieval_only else rag.answer
    mode = "retrieval_and_guardrails_offline" if args.retrieval_only else "end_to_end_groq"

    records: list[dict[str, Any]] = []
    for case in cases:
        rec = evaluate_case(case, runner=runner)
        records.append(rec)
        if args.verbose:
            print(
                f"[{rec['id']}] err={rec['error']} rel={rec['relevance_score']} "
                f"src={rec['source_matched']} div={rec['numeric_diverged']} "
                f"rob={rec['robustness_passed']} ({rec['latency_ms']} ms)"
            )

    summary = summarize(records, mode=mode, csv_sha256=csv_sha256)
    export_results(args.output_dir, summary, records)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
