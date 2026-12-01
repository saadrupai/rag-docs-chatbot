"""Evaluate retrieval, the hallucination guardrail and end-to-end answers.

    python -m eval.run                                   # bm25 vs vector vs hybrid, in-memory vectors
    python -m eval.run --store pgvector --dsn postgresql://rag:rag@localhost:5433/rag
    python -m eval.run --sweep                           # calibrate guardrail thresholds
    python -m eval.run --modes bm25,hybrid,graph         # GraphRAG on Neo4j (bolt://localhost:7687)
    LLM_PROVIDER=anthropic ANTHROPIC_API_KEY=... python -m eval.run --judge --price-in 3 --price-out 15

Metrics
  recall@1 / recall@k   share of single-fact questions whose relevant chunk is ranked 1st / in the top k
  MRR                   mean reciprocal rank of the first relevant chunk (top 10)
  multi-hop complete@k  share of multi-hop questions with EVERY needed chunk in the top k
  answered (answerable) guardrail lets answerable questions through (1 - false refusals)
  refused (unanswerable) guardrail blocks questions the docs don't cover
  answer accuracy       answerable: grounded and contains an expected fact; unanswerable: refused
  faithfulness          (--judge) LLM-as-judge: every claim in the answer is supported by the sources
  latency               retrieval time per query (p50 / p95), excluding the LLM call
  cost                  (--price-in/--price-out, USD per 1M tokens) average LLM cost per answered query
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.chunking import Chunk, chunk_text  # noqa: E402
from app.embeddings import FastEmbedEmbedder, HashingEmbedder, OpenAIEmbedder  # noqa: E402
from app.hybrid import HybridRetriever  # noqa: E402
from app.index import BM25Index, Hit  # noqa: E402
from app.llm import from_env as llm_from_env  # noqa: E402
from app.rag import RAG  # noqa: E402

DOCS = [ROOT / "sample_docs" / "acme-cloud-handbook.md", *sorted((ROOT / "eval" / "docs").glob("*.md"))]
DATASET = ROOT / "eval" / "dataset.jsonl"

JUDGE_PROMPT = """You check whether an answer is fully supported by the given sources.
Reply with exactly one word: YES if every factual claim in the ANSWER is stated in the SOURCES,
otherwise NO."""


@dataclass
class Case:
    id: str
    type: str
    question: str
    relevant: list[str]
    answer: list[str]
    relevant_groups: list[list[str]] = field(default_factory=list)  # multi-hop: one phrase list per fact

    @property
    def answerable(self) -> bool:
        return self.type != "unanswerable"


@dataclass
class Row:
    case: Case
    rank: int | None            # rank of the first relevant chunk in the top 10, None if absent
    confident: bool             # guardrail decision
    top_score: float            # strongest evidence score (bm25 or cosine), for threshold sweeps
    latency_ms: float
    complete: bool = False      # multi-hop: every relevant group found in the top k
    complete2: bool = False     # multi-hop: every relevant group found in the top 2 (the hard version)
    answer: str = ""
    grounded: bool = False
    correct: bool = False
    faithful: bool | None = None
    usage: dict = field(default_factory=dict)


def load_cases() -> list[Case]:
    return [Case(**json.loads(line)) for line in DATASET.read_text().splitlines() if line.strip()]


def load_chunks(max_words: int, overlap: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    for p in DOCS:
        chunks.extend(chunk_text(p.name, p.read_text(), max_words=max_words, overlap_words=overlap))
    return chunks


def make_embedder(kind: str):
    if kind == "hashing":
        return HashingEmbedder()
    if kind == "openai":
        import os

        return OpenAIEmbedder(os.environ["OPENAI_API_KEY"])
    return FastEmbedEmbedder()


def evidence_score(mode: str, hits: list[Hit]) -> float:
    """Strongest evidence among retrieved hits on the scale the guardrail uses for this mode."""
    if not hits:
        return 0.0
    key = "bm25" if mode == "bm25" else "cosine"
    return max(h.meta.get(key, float("-inf")) for h in hits)


def first_relevant_rank(hits: list[Hit], phrases: list[str]) -> int | None:
    for rank, h in enumerate(hits, 1):
        if any(p.lower() in h.chunk.text.lower() for p in phrases):
            return rank
    return None


def all_groups_found(hits: list[Hit], groups: list[list[str]]) -> bool:
    return bool(groups) and all(first_relevant_rank(hits, g) is not None for g in groups)


def run_mode(mode: str, retriever, cases: list[Case], llm, k: int, judge: bool) -> list[Row]:
    rag = RAG(retriever, llm, k=k)
    rows: list[Row] = []
    for c in cases:
        t0 = time.perf_counter()
        top10 = retriever.search(c.question, 10)
        latency = (time.perf_counter() - t0) * 1000
        hits = top10[:k]
        row = Row(c, first_relevant_rank(top10, c.relevant) if c.relevant else None,
                  rag.confident(hits), evidence_score(mode, hits), latency,
                  complete=all_groups_found(hits, c.relevant_groups),
                  complete2=all_groups_found(top10[:2], c.relevant_groups))

        a = rag.ask(c.question)
        row.answer, row.grounded = a.text, a.grounded
        row.usage = dict(getattr(llm, "last_usage", {}) or {}) if a.grounded else {}
        if c.answerable:
            row.correct = a.grounded and any(x.lower() in a.text.lower() for x in c.answer)
        else:
            row.correct = not a.grounded
        if judge and a.grounded:
            sources = "\n\n".join(f"[{i}] {h.chunk.text}" for i, h in enumerate(hits, 1))
            verdict = llm.complete(JUDGE_PROMPT, f"SOURCES:\n{sources}\n\nANSWER:\n{a.text}")
            row.faithful = verdict.strip().upper().startswith("YES")
        rows.append(row)
    return rows


def pct(xs: list[bool]) -> float:
    return 100.0 * sum(xs) / len(xs) if xs else 0.0


def summarize(rows: list[Row], k: int, price_in: float, price_out: float) -> dict:
    ans = [r for r in rows if r.case.answerable]
    una = [r for r in rows if not r.case.answerable]
    single = [r for r in ans if r.case.relevant]          # one relevant chunk: recall@k, MRR
    multi = [r for r in ans if r.case.relevant_groups]   # facts spread over several chunks
    lat = sorted(r.latency_ms for r in rows)

    def retrieval(sub: list[Row]) -> dict:
        return {"recall@1": pct([r.rank == 1 for r in sub]),
                f"recall@{k}": pct([r.rank is not None and r.rank <= k for r in sub]),
                "mrr": statistics.mean([1 / r.rank if r.rank else 0.0 for r in sub]) if sub else 0.0}

    s = {
        "n_answerable": len(ans), "n_unanswerable": len(una), "n_multihop": len(multi),
        **retrieval(single),
        f"multihop_complete@{k}": pct([r.complete for r in multi]),
        "multihop_complete@2": pct([r.complete2 for r in multi]),
        "by_type": {t: retrieval([r for r in ans if r.case.type == t]) for t in ("lexical", "paraphrase")},
        "answered_answerable": pct([r.confident for r in ans]),
        "refused_unanswerable": pct([not r.confident for r in una]),
        "answer_accuracy": pct([r.correct for r in rows]),
        "latency_p50_ms": statistics.median(lat),
        "latency_p95_ms": lat[min(len(lat) - 1, int(round(0.95 * (len(lat) - 1))))],
    }
    judged = [r.faithful for r in rows if r.faithful is not None]
    if judged:
        s["faithfulness"] = pct(judged)
    used = [r.usage for r in rows if r.usage]
    if used:
        tin = statistics.mean(u.get("input", 0) for u in used)
        tout = statistics.mean(u.get("output", 0) for u in used)
        s["avg_tokens_in"], s["avg_tokens_out"] = round(tin), round(tout)
        if price_in or price_out:
            s["avg_cost_usd"] = (tin * price_in + tout * price_out) / 1_000_000
    return s


def sweep(rows: list[Row], lo: float, hi: float, step: float) -> tuple[float, list[tuple[float, float, float]]]:
    """Pick the threshold that maximises balanced accuracy between answering answerable
    questions and refusing unanswerable ones. Ties go to the lower (more helpful) threshold."""
    ans = [r.top_score for r in rows if r.case.answerable]
    una = [r.top_score for r in rows if not r.case.answerable]
    table, best, best_t = [], -1.0, lo
    for i in range(int(round((hi - lo) / step)) + 1):
        t = round(lo + i * step, 4)  # index-based, so float error can't drift across a boundary
        kept = pct([x >= t for x in ans])
        refused = pct([x < t for x in una])
        table.append((t, kept, refused))
        if (kept + refused) / 2 > best:
            best, best_t = (kept + refused) / 2, t
    return best_t, table


def fmt_table(results: dict, k: int) -> str:
    cols = ["recall@1", f"recall@{k}", "mrr", "multihop_complete@2", f"multihop_complete@{k}", "answered_answerable",
            "refused_unanswerable", "answer_accuracy", "latency_p50_ms", "latency_p95_ms"]
    names = ["Recall@1", f"Recall@{k}", "MRR", "Multi-hop complete@2", f"Multi-hop complete@{k}", "Answered (answerable)",
             "Refused (unanswerable)", "Answer accuracy", "p50 ms", "p95 ms"]
    extra = [c for c in ("faithfulness", "avg_tokens_in", "avg_tokens_out", "avg_cost_usd")
             if any(c in r for r in results.values())]
    lines = ["| Retriever | " + " | ".join(names + extra) + " |",
             "|---|" + "---|" * (len(names) + len(extra))]
    for mode, s in results.items():
        vals = []
        for c in cols + extra:
            v = s.get(c, "")
            if c == "mrr":
                vals.append(f"{v:.3f}")
            elif c.startswith("latency"):
                vals.append(f"{v:.1f}")
            elif c == "avg_cost_usd":
                vals.append(f"${v:.5f}")
            elif isinstance(v, float):
                vals.append(f"{v:.0f}%")
            else:
                vals.append(str(v))
        lines.append(f"| {mode} | " + " | ".join(vals) + " |")
    lines += ["", "Recall@1 by question type:", "",
              "| Retriever | Exact wording | Paraphrased |", "|---|---|---|"]
    for mode, s in results.items():
        b = s["by_type"]
        lines.append(f"| {mode} | {b['lexical']['recall@1']:.0f}% | {b['paraphrase']['recall@1']:.0f}% |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modes", default="bm25,vector,hybrid,hybrid+rerank")
    ap.add_argument("--store", choices=["memory", "pgvector"], default="memory")
    ap.add_argument("--dsn", default="postgresql://rag:rag@localhost:5433/rag")
    ap.add_argument("--embedder", choices=["fastembed", "hashing", "openai"], default="fastembed")
    ap.add_argument("--neo4j-url", default="bolt://localhost:7687")
    ap.add_argument("--neo4j-user", default="neo4j")
    ap.add_argument("--neo4j-password", default="ragpassword")
    ap.add_argument("--chunk-words", type=int, default=60)
    ap.add_argument("--overlap", type=int, default=15)
    ap.add_argument("-k", type=int, default=4)
    ap.add_argument("--min-cosine", type=float, default=0.625)
    ap.add_argument("--bm25-min", type=float, default=0.2)
    ap.add_argument("--judge", action="store_true", help="LLM-as-judge faithfulness (needs an API key)")
    ap.add_argument("--price-in", type=float, default=0.0, help="USD per 1M input tokens")
    ap.add_argument("--price-out", type=float, default=0.0, help="USD per 1M output tokens")
    ap.add_argument("--sweep", action="store_true", help="print guardrail threshold sweeps")
    ap.add_argument("--out", type=Path, default=ROOT / "eval" / "results")
    args = ap.parse_args()

    cases, chunks, llm = load_cases(), load_chunks(args.chunk_words, args.overlap), llm_from_env()
    if args.judge and llm.name == "extractive":
        ap.error("--judge needs an LLM: set ANTHROPIC_API_KEY or OPENAI_API_KEY")
    modes = args.modes.split(",")

    bm25 = BM25Index()
    bm25.add(chunks)
    vector, emb = None, None
    if any(m != "bm25" for m in modes):
        emb = make_embedder(args.embedder)
    if any(m not in ("bm25", "graph") for m in modes):
        if args.store == "pgvector":
            from app.vector_index import PgVectorIndex

            vector = PgVectorIndex(args.dsn, emb, table=f"eval_chunks_{emb.dim}", min_cosine=args.min_cosine)
            vector.drop()
            vector = PgVectorIndex(args.dsn, emb, table=f"eval_chunks_{emb.dim}", min_cosine=args.min_cosine)
        else:
            from app.vector_index import MemoryVectorIndex

            vector = MemoryVectorIndex(emb, min_cosine=args.min_cosine)
        t0 = time.perf_counter()
        vector.add(chunks)
        print(f"embedded {len(chunks)} chunks with {emb.name} in {time.perf_counter() - t0:.1f}s", file=sys.stderr)

    retrievers = {"bm25": bm25, "vector": vector}
    if vector is not None:
        retrievers["hybrid"] = HybridRetriever(bm25, vector, cosine_min=args.min_cosine)
        if "hybrid+rerank" in modes:
            from app.rerank import CrossEncoderReranker

            retrievers["hybrid+rerank"] = HybridRetriever(bm25, vector, cosine_min=args.min_cosine,
                                                          reranker=CrossEncoderReranker())
    if "graph" in modes:
        from app.graph_index import Neo4jGraphIndex

        graph = Neo4jGraphIndex(args.neo4j_url, args.neo4j_user, args.neo4j_password, emb,
                                min_cosine=args.min_cosine, label_prefix="Eval")
        graph.drop()
        t0 = time.perf_counter()
        graph.add(chunks)
        print(f"built Neo4j graph ({len(graph)} chunks, entities: {graph.entity_stats(8)}) "
              f"in {time.perf_counter() - t0:.1f}s", file=sys.stderr)
        retrievers["graph"] = graph

    results, all_rows = {}, {}
    for m in modes:
        rows = run_mode(m, retrievers[m], cases, llm, args.k, args.judge)
        all_rows[m] = rows
        results[m] = summarize(rows, args.k, args.price_in, args.price_out)

    setup = (f"{len(cases)} questions ({sum(bool(c.relevant) for c in cases)} single-fact, "
             f"{sum(bool(c.relevant_groups) for c in cases)} multi-hop, "
             f"{sum(not c.answerable for c in cases)} unanswerable) over {len(DOCS)} documents / "
             f"{len(chunks)} chunks ({args.chunk_words} words, {args.overlap} overlap), k={args.k}. "
             f"Vectors: {args.store}" + (f", {emb.name}" if emb else "")
             + (", Neo4j GraphRAG" if "graph" in modes else "")
             + f". LLM: {llm.name}. Guardrail: BM25 >= {args.bm25_min} (bm25 mode), "
             f"cosine >= {args.min_cosine} (vector/hybrid/graph).")
    report = [f"# Eval results ({datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC)", "", setup, "",
              fmt_table(results, args.k)]

    if args.sweep:
        for m in modes:
            lo, hi, step = (0.0, 4.0, 0.25) if m == "bm25" else (0.40, 0.90, 0.025)
            best, table = sweep(all_rows[m], lo, hi, step)
            report += ["", f"Guardrail sweep for {m} (answerable kept % / unanswerable refused %), best = {best}:", "",
                       "| Threshold | Answered | Refused |", "|---|---|---|"]
            report += [f"| {t} | {a:.0f}% | {r:.0f}% |" for t, a, r in table]

    failures = []
    for m, rows in all_rows.items():
        for r in rows:
            if not r.correct:
                why = ("refused" if not r.grounded else "missing expected fact") if r.case.answerable else "answered"
                failures.append(f"| {m} | {r.case.id} | {why} | rank {r.rank} | {r.top_score:.3f} |")
    if failures:
        report += ["", "Misses:", "", "| Retriever | Question | Why | Relevant chunk | Evidence score |",
                   "|---|---|---|---|---|", *failures]

    text = "\n".join(report)
    print(text)
    args.out.mkdir(parents=True, exist_ok=True)
    tag = f"{args.store}-{args.embedder}"
    (args.out / f"latest-{tag}.md").write_text(text + "\n")
    (args.out / f"latest-{tag}.json").write_text(json.dumps({"setup": setup, "results": results}, indent=2))


if __name__ == "__main__":
    main()
