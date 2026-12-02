"""CLI unificado para execução da suíte de avaliação (EVAL) de IA.

Exemplos de uso:
    python -m eval.run_eval --components rag ml
    python -m eval.run_eval --components rag ml llm --output eval/results/latest_report.json
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from eval.eval_llm import run_llm_eval
from eval.eval_ml import run_ml_eval
from eval.eval_rag import run_rag_eval

DEFAULT_OUTPUT = Path(__file__).resolve().parent / "results" / "latest_report.json"


def run_all(components: list[str], output_path: Path | None = DEFAULT_OUTPUT) -> dict[str, Any]:
    report: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "components_requested": components,
        "results": {},
    }

    if "rag" in components:
        print("\n[EVAL] Executando avaliação real do RAG (SentenceTransformer + FAISS + roteamento)...")
        report["results"]["rag"] = run_rag_eval()

    if "ml" in components:
        print("\n[EVAL] Executando avaliação real do modelo de ML (RandomForest salvo vs XGBoost)...")
        report["results"]["ml"] = run_ml_eval()

    if "llm" in components:
        print("\n[EVAL] Executando avaliação real end-to-end do RAG + LLM Groq...")
        report["results"]["llm"] = run_llm_eval()

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"\n[EVAL] Relatório salvo em: {output_path}")

    return report


def _print_summary(report: dict[str, Any]) -> None:
    print("\n" + "=" * 72)
    print("RESUMO DA AVALIAÇÃO DE IA (EVAL)")
    print("=" * 72)
    for name, res in report["results"].items():
        print(f"\n--- {name.upper()} (status: {res.get('status')}) ---")
        if res.get("status") != "completed":
            print("Motivo:", res.get("reason"))
            continue
        if name == "ml":
            rf = res["saved_model"]["metrics"]
            xgb = res["xgboost_comparison"]["metrics"]
            print(
                f"RandomForest (salvo): Acc={rf['accuracy']} | BalAcc={rf['balanced_accuracy']} | "
                f"Prec(1)={rf['precision_pos']} | Rec(1)={rf['recall_pos']} | F1(1)={rf['f1_pos']} | "
                f"ROC-AUC={rf['roc_auc']} | PR-AUC={rf['pr_auc']} | CM={rf['confusion_matrix']['matrix']}"
            )
            print(
                f"XGBoost (comparação): Acc={xgb['accuracy']} | BalAcc={xgb['balanced_accuracy']} | "
                f"Prec(1)={xgb['precision_pos']} | Rec(1)={xgb['recall_pos']} | F1(1)={xgb['f1_pos']} | "
                f"ROC-AUC={xgb['roc_auc']} | PR-AUC={xgb['pr_auc']} | CM={xgb['confusion_matrix']['matrix']}"
            )
        else:
            for k, v in res.get("summary", {}).items():
                print(f"  {k}: {v}")
    print("=" * 72)


def main() -> None:
    parser = argparse.ArgumentParser(description="Executa avaliações reais de IA (RAG, ML e LLM).")
    parser.add_argument(
        "--components",
        nargs="+",
        choices=["rag", "ml", "llm"],
        default=["rag", "ml", "llm"],
        help="Componentes a avaliar (padrão: rag ml llm).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Caminho do relatório JSON de saída.",
    )
    args = parser.parse_args()
    report = run_all(args.components, args.output)
    _print_summary(report)


if __name__ == "__main__":
    main()
