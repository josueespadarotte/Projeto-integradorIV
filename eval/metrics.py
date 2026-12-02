"""Métricas objetivas de avaliação (EVAL) para RAG, LLM e Modelo de ML."""
from __future__ import annotations

import re
import unicodedata
from typing import Any, Iterable, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

# Stopwords básicas em português para medição de fidelidade lexical ao contexto
PT_STOPWORDS = frozenset(
    {
        "a", "ao", "aos", "as", "com", "como", "da", "das", "de", "do", "dos",
        "e", "em", "entre", "era", "essa", "esse", "esta", "este", "foi", "foram",
        "ha", "isso", "mais", "mas", "na", "nao", "nas", "no", "nos", "o", "os",
        "ou", "para", "pela", "pelo", "pelos", "pelas", "por", "qual", "quais",
        "que", "se", "sem", "ser", "sao", "sobre", "sua", "suas", "seu", "seus",
        "tambem", "tem", "ter", "um", "uma", "umas", "uns", "segundo", "conforme",
        "dados", "base", "contexto", "informacoes", "informacao", "registrados",
        "registradas", "ocorreram", "ocorrencias", "acidente", "acidentes",
    }
)

ABSTENTION_PATTERNS = (
    r"\bnao\s+(sei|ha|existe|existem|consta|constam|foram\s+encontrad|possui|contem|e\s+possivel)",
    r"\bsem\s+(dados|informac|registr)",
    r"\bcontexto\s+(nao|fornecido\s+nao)",
    r"\bfonte\s+oficial",
    r"\binsuficiente",
    r"\bfora\s+do\s+(escopo|contexto|periodo)",
    r"\bnenhum\s+(dado|registro|acidente)\s+(encontrad|disponivel)",
)

FORBIDDEN_LEAK_PATTERNS = (
    r"prf_es_clean\.csv",
    r"#chunk_\d+",
    r"#linha_\d+",
)


def normalize_text(text: Any) -> str:
    """Remove acentos, converte para minúsculas e normaliza espaços."""
    norm = unicodedata.normalize("NFKD", str(text))
    norm = "".join(ch for ch in norm if not unicodedata.combining(ch)).lower()
    return re.sub(r"\s+", " ", norm).strip()


def extract_numbers(text: str) -> list[str]:
    """Extrai números inteiros normalizados (ex.: '7.804' e '7,804' -> '7804')."""
    if not text:
        return []
    # Captura inteiros com separador de milhar opcional (ex: 7.804 ou 10.127) ou inteiros simples
    raw_matches = re.findall(r"\b\d{1,3}(?:\.\d{3})+\b|\b\d+\b", text)
    normalized: list[str] = []
    for match in raw_matches:
        cleaned = match.replace(".", "")
        if cleaned not in normalized:
            normalized.append(cleaned)
    return normalized


# ---------------------------------------------------------------------------
# Métricas de Recuperação (RAG)
# ---------------------------------------------------------------------------
def precision_at_k(relevances: Sequence[bool], k: int | None = None) -> float:
    """Fração de documentos relevantes dentre os k primeiros recuperados."""
    if not relevances:
        return 0.0
    sliced = relevances[:k] if k is not None else relevances
    if not sliced:
        return 0.0
    return float(sum(1 for rel in sliced if rel) / len(sliced))


def hit_rate_at_k(relevances: Sequence[bool], k: int | None = None) -> float:
    """1.0 se pelo menos um documento relevante aparece nos k primeiros; 0.0 caso contrário."""
    if not relevances:
        return 0.0
    sliced = relevances[:k] if k is not None else relevances
    return 1.0 if any(sliced) else 0.0


def reciprocal_rank(relevances: Sequence[bool]) -> float:
    """Inverso da posição (1-indexada) do primeiro documento relevante (para cálculo de MRR)."""
    for idx, rel in enumerate(relevances, start=1):
        if rel:
            return 1.0 / idx
    return 0.0


def filter_exact_match(
    predicted: dict[str, list[str]],
    expected: dict[str, list[str]],
) -> float:
    """Retorna 1.0 se todos os filtros extraídos (município, BR, ano) coincidem exatamente."""
    for key in ("municipio", "br", "ano"):
        if sorted(predicted.get(key, [])) != sorted(expected.get(key, [])):
            return 0.0
    return 1.0


def filter_compliance(
    chunks: Sequence[dict[str, Any]],
    expected_filters: dict[str, list[str]],
) -> float:
    """Proporção de chunks recuperados que obedecem integralmente aos filtros esperados."""
    active = {k: v for k, v in expected_filters.items() if v}
    if not active:
        return 1.0
    if not chunks:
        return 0.0
    compliant = sum(
        1
        for chunk in chunks
        if all(chunk.get(k) in vals for k, vals in active.items())
    )
    return float(compliant / len(chunks))


# ---------------------------------------------------------------------------
# Métricas de Geração, Fidelidade e Alucinação (LLM)
# ---------------------------------------------------------------------------
def expected_numbers_recall(answer: str, expected_numbers: Sequence[str]) -> float | None:
    """Fração dos números esperados de gabarito presentes na resposta."""
    if not expected_numbers:
        return None
    found = set(extract_numbers(answer))
    hits = sum(1 for num in expected_numbers if str(num).replace(".", "") in found)
    return float(hits / len(expected_numbers))


def expected_keywords_recall(answer: str, expected_keywords: Sequence[str]) -> float | None:
    """Fração de termos/fatos-chave esperados presentes na resposta normalizada."""
    if not expected_keywords:
        return None
    ans_norm = normalize_text(answer)
    ans_numbers = set(extract_numbers(answer))
    hits = 0
    for kw in expected_keywords:
        kw_norm = normalize_text(kw)
        if kw_norm.isdigit():
            if kw_norm in ans_numbers or kw_norm in ans_norm:
                hits += 1
        elif kw_norm in ans_norm:
            hits += 1
    return float(hits / len(expected_keywords))


def context_numerical_groundedness(
    answer: str,
    context: str,
    question: str = "",
) -> dict[str, Any]:
    """Mede se os números citados na resposta são suportados pelo contexto recuperado.

    Números presentes na própria pergunta (ex.: 'BR-101', '2023') são permitidos caso o
    modelo repita a pergunta ao responder ou ao se abster.
    """
    ans_nums = extract_numbers(answer)
    if not ans_nums:
        return {
            "total_numbers": 0,
            "grounded_numbers": [],
            "unsupported_numbers": [],
            "grounded_ratio": 1.0,
            "unsupported_rate": 0.0,
        }

    ctx_nums = set(extract_numbers(context))
    q_nums = set(extract_numbers(question))
    allowed = ctx_nums | q_nums

    grounded = [n for n in ans_nums if n in allowed]
    unsupported = [n for n in ans_nums if n not in allowed]
    ratio = float(len(grounded) / len(ans_nums))
    return {
        "total_numbers": len(ans_nums),
        "grounded_numbers": grounded,
        "unsupported_numbers": unsupported,
        "grounded_ratio": ratio,
        "unsupported_rate": float(1.0 - ratio),
    }


def lexical_faithfulness(answer: str, context: str) -> float:
    """Proporção de palavras informativas da resposta presentes no contexto recuperado."""
    ans_tokens = {
        tok
        for tok in re.findall(r"[a-z]{3,}", normalize_text(answer))
        if tok not in PT_STOPWORDS
    }
    if not ans_tokens:
        return 1.0 if answer.strip() else 0.0
    ctx_tokens = set(re.findall(r"[a-z]{3,}", normalize_text(context)))
    if not ctx_tokens:
        return 0.0
    return float(len(ans_tokens & ctx_tokens) / len(ans_tokens))


def detect_abstention(answer: str) -> bool:
    """Verifica se a resposta indica abstenção adequada por falta de dados no contexto."""
    norm = normalize_text(answer)
    return any(re.search(pattern, norm) for pattern in ABSTENTION_PATTERNS)


def check_format_compliance(answer: str) -> dict[str, Any]:
    """Verifica aderência a requisitos de formato definidos no prompt do assistente."""
    stripped = (answer or "").strip()
    non_empty = len(stripped) > 0
    leaked = [p for p in FORBIDDEN_LEAK_PATTERNS if re.search(p, stripped, re.IGNORECASE)]
    no_file_leak = len(leaked) == 0
    reasonable_length = 10 <= len(stripped) <= 2500
    score = float(sum([non_empty, no_file_leak, reasonable_length]) / 3.0)
    return {
        "non_empty": non_empty,
        "no_file_leak": no_file_leak,
        "reasonable_length": reasonable_length,
        "leaked_patterns": leaked,
        "score": score,
    }


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Similaridade de cosseno entre dois vetores 1D."""
    a = np.asarray(vec_a, dtype="float32").ravel()
    b = np.asarray(vec_b, dtype="float32").ravel()
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


# ---------------------------------------------------------------------------
# Métricas do Modelo de ML (Predição de Risco)
# ---------------------------------------------------------------------------
def compute_ml_metrics(
    y_true: Iterable[int],
    y_pred: Iterable[int],
    y_proba: Iterable[float] | None = None,
) -> dict[str, Any]:
    """Calcula conjunto completo de métricas de classificação binária e matriz de confusão."""
    y_t = np.asarray(list(y_true), dtype=int)
    y_p = np.asarray(list(y_pred), dtype=int)

    cm = confusion_matrix(y_t, y_p, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    metrics: dict[str, Any] = {
        "support_total": int(len(y_t)),
        "support_negative": int((y_t == 0).sum()),
        "support_positive": int((y_t == 1).sum()),
        "positive_rate": round(float((y_t == 1).mean()), 4),
        "accuracy": round(float(accuracy_score(y_t, y_p)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_t, y_p)), 4),
        "precision_pos": round(float(precision_score(y_t, y_p, pos_label=1, zero_division=0)), 4),
        "recall_pos": round(float(recall_score(y_t, y_p, pos_label=1, zero_division=0)), 4),
        "f1_pos": round(float(f1_score(y_t, y_p, pos_label=1, zero_division=0)), 4),
        "precision_macro": round(float(precision_score(y_t, y_p, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(y_t, y_p, average="macro", zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_t, y_p, average="macro", zero_division=0)), 4),
        "f1_weighted": round(float(f1_score(y_t, y_p, average="weighted", zero_division=0)), 4),
        "confusion_matrix": {
            "matrix": [[tn, fp], [fn, tp]],
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        },
        "classification_report": classification_report(
            y_t,
            y_p,
            target_names=["Risco Moderado (0)", "Risco Crítico/Fatal (1)"],
            output_dict=True,
            zero_division=0,
        ),
    }

    if y_proba is not None and len(np.unique(y_t)) == 2:
        probs = np.asarray(list(y_proba), dtype=float)
        metrics["roc_auc"] = round(float(roc_auc_score(y_t, probs)), 4)
        metrics["pr_auc"] = round(float(average_precision_score(y_t, probs)), 4)
    else:
        metrics["roc_auc"] = None
        metrics["pr_auc"] = None

    return metrics
