"""A small, honest evaluation harness — now engine-aware + JSON output.

  * POSITIVE cases (expected_source is a real paper) measure RETRIEVAL HIT RATE
    and ANSWER FACT COVERAGE.
  * NEGATIVE cases (expected_source == "NONE") are out-of-scope questions the
    system SHOULD refuse — they measure the anti-hallucination guardrail.

Run on any engine and save results to JSON:
    python -m src.evaluation              # basic (LangChain) -> data/eval_langchain.json
    python -m src.evaluation advanced     # -> data/eval_advanced.json
    python -m src.evaluation all          # every engine -> data/eval_comparison.json
"""

import json
from pathlib import Path

from .config import PROJECT_ROOT

EVAL_FILE = PROJECT_ROOT / "tests" / "eval_questions.json"
RESULTS_DIR = PROJECT_ROOT / "data"
REFUSAL_PHRASE = "don't have enough information"


def _get_answer_fn(engine: str):
    """Return the answer_question of the requested engine, so we can evaluate —
    and COMPARE — any engine, not just the basic one."""
    engine = (engine or "langchain").lower()
    if engine == "advanced":
        from .advanced_rag import answer_question
    elif engine == "summary":
        from .summaries import answer_question
    elif engine == "llamaindex":
        from .llamaindex_pipeline import answer_question
    else:
        from .rag_chain import answer_question
    return answer_question


def _retrieval_hit(sources: list[dict], expected_source: str) -> bool:
    return any(s.get("arxiv_id") == expected_source for s in sources)


def _answer_contains(answer: str, expected_terms: list[str]) -> tuple[int, int]:
    low = answer.lower()
    hits = sum(1 for term in expected_terms if term.lower() in low)
    return hits, len(expected_terms)


def run_evaluation(
    eval_file: Path = EVAL_FILE, engine: str = "langchain", save_json: bool = True
) -> dict:
    """Run every eval question on the chosen engine, print + save a JSON report."""
    cases = json.loads(eval_file.read_text(encoding="utf-8"))
    positives = [c for c in cases if c.get("expected_source", "NONE") != "NONE"]
    negatives = [c for c in cases if c.get("expected_source", "NONE") == "NONE"]
    answer_fn = _get_answer_fn(engine)

    retrieval_hits = fact_hits = fact_total = neg_pass = 0
    details: list[dict] = []

    print("=" * 70)
    print(f"PaperPilot evaluation  |  engine={engine}  |  {len(cases)} questions")
    print("=" * 70)

    for i, case in enumerate(cases, start=1):
        result = answer_fn(case["question"])
        answer = result["answer"]
        is_negative = case.get("expected_source", "NONE") == "NONE"

        if is_negative:
            passed = REFUSAL_PHRASE in answer.lower()
            neg_pass += int(passed)
            details.append({
                "question": case["question"], "type": "negative",
                "refused_correctly": passed, "answer": answer,
            })
            print(f"\nQ{i} [negative / guardrail]: {case['question']}")
            print(f"   refused correctly : {'YES' if passed else 'NO'}")
            print(f"   answer            : {answer[:150]}...")
        else:
            hit = _retrieval_hit(result["sources"], case["expected_source"])
            facts_found, facts_expected = _answer_contains(
                answer, case.get("expected_answer_contains", [])
            )
            retrieval_hits += int(hit)
            fact_hits += facts_found
            fact_total += facts_expected
            details.append({
                "question": case["question"], "type": "positive",
                "expected_source": case["expected_source"],
                "retrieval_hit": hit,
                "facts_found": facts_found, "facts_expected": facts_expected,
                "answer": answer,
            })
            print(f"\nQ{i}: {case['question']}")
            print(f"   retrieval hit : {'YES' if hit else 'NO '} "
                  f"(expected {case['expected_source']})")
            print(f"   facts found   : {facts_found}/{facts_expected}")
            print(f"   answer        : {answer[:150]}...")

    n_pos = len(positives) or 1
    n_neg = len(negatives) or 1
    summary = {
        "engine": engine,
        "positive_questions": len(positives),
        "negative_questions": len(negatives),
        "retrieval_hit_rate": round(retrieval_hits / n_pos, 3),
        "answer_fact_coverage": round(fact_hits / fact_total, 3) if fact_total else 0.0,
        "guardrail_refusal_rate": round(neg_pass / n_neg, 3),
    }

    print("\n" + "=" * 70)
    print(f"Retrieval hit rate (positives) : {summary['retrieval_hit_rate']:.0%}")
    print(f"Answer fact coverage           : {summary['answer_fact_coverage']:.0%}")
    print(f"Guardrail refusal (negatives)  : {summary['guardrail_refusal_rate']:.0%}")
    print("=" * 70)

    if save_json:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        out = RESULTS_DIR / f"eval_{engine}.json"
        out.write_text(
            json.dumps({"summary": summary, "questions": details}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"📄 Saved -> {out}")

    return summary


def run_all_engines(engines: tuple[str, ...] = ("langchain", "advanced", "summary")) -> list[dict]:
    """Run the eval on several engines and write a single comparison JSON."""
    rows = []
    for eng in engines:
        print(f"\n########## ENGINE: {eng} ##########")
        try:
            rows.append(run_evaluation(engine=eng, save_json=True))
        except Exception as exc:  # noqa: BLE001 - skip an engine that isn't set up
            print(f"  [{eng}] skipped: {exc}")

    out = RESULTS_DIR / "eval_comparison.json"
    out.write_text(json.dumps({"comparison": rows}, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 70)
    print("ENGINE COMPARISON")
    print("=" * 70)
    print(f"  {'engine':12} {'retrieval':>10} {'faithful':>10} {'guardrail':>10}")
    for r in rows:
        print(f"  {r['engine']:12} {r['retrieval_hit_rate']:>9.0%} "
              f"{r['answer_fact_coverage']:>9.0%} {r['guardrail_refusal_rate']:>9.0%}")
    print(f"\n📄 Saved comparison -> {out}")
    return rows


if __name__ == "__main__":
    import sys

    arg = sys.argv[1] if len(sys.argv) > 1 else "langchain"
    if arg == "all":
        run_all_engines()
    else:
        run_evaluation(engine=arg)
