# Eval results (2026-12-01 18:10 UTC)

35 questions (27 answerable, 8 unanswerable) over 2 documents / 23 chunks (60 words, 15 overlap), k=4. Vectors: pgvector, fastembed:BAAI/bge-small-en-v1.5. LLM: extractive. Guardrail: BM25 >= 0.2 (bm25 mode), cosine >= 0.625 (vector/hybrid).

| Retriever | Recall@1 | Recall@4 | MRR | Answered (answerable) | Refused (unanswerable) | Answer accuracy | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|---|
| bm25 | 63% | 74% | 0.680 | 85% | 38% | 54% | 0.0 | 0.0 |
| vector | 63% | 89% | 0.758 | 93% | 75% | 63% | 6.2 | 7.9 |
| hybrid | 70% | 93% | 0.805 | 93% | 75% | 63% | 6.2 | 6.8 |
| hybrid+rerank | 81% | 96% | 0.874 | 89% | 75% | 63% | 237.6 | 336.9 |

Recall@1 by question type:

| Retriever | Exact wording | Paraphrased |
|---|---|---|
| bm25 | 100% | 33% |
| vector | 83% | 47% |
| hybrid | 100% | 47% |
| hybrid+rerank | 100% | 67% |

Guardrail sweep for bm25 (answerable kept % / unanswerable refused %), best = 2.75:

| Threshold | Answered | Refused |
|---|---|---|
| 0.0 | 100% | 0% |
| 0.25 | 85% | 38% |
| 0.5 | 85% | 38% |
| 0.75 | 85% | 38% |
| 1.0 | 85% | 38% |
| 1.25 | 85% | 38% |
| 1.5 | 85% | 38% |
| 1.75 | 81% | 38% |
| 2.0 | 78% | 38% |
| 2.25 | 70% | 50% |
| 2.5 | 70% | 75% |
| 2.75 | 67% | 88% |
| 3.0 | 63% | 88% |
| 3.25 | 52% | 88% |
| 3.5 | 48% | 88% |
| 3.75 | 44% | 100% |
| 4.0 | 41% | 100% |

Guardrail sweep for vector (answerable kept % / unanswerable refused %), best = 0.625:

| Threshold | Answered | Refused |
|---|---|---|
| 0.4 | 100% | 0% |
| 0.425 | 100% | 0% |
| 0.45 | 100% | 0% |
| 0.475 | 100% | 0% |
| 0.5 | 100% | 12% |
| 0.525 | 100% | 25% |
| 0.55 | 100% | 38% |
| 0.575 | 100% | 50% |
| 0.6 | 100% | 62% |
| 0.625 | 93% | 75% |
| 0.65 | 85% | 75% |
| 0.675 | 70% | 88% |
| 0.7 | 56% | 88% |
| 0.725 | 41% | 88% |
| 0.75 | 19% | 88% |
| 0.775 | 7% | 100% |
| 0.8 | 4% | 100% |
| 0.825 | 0% | 100% |
| 0.85 | 0% | 100% |
| 0.875 | 0% | 100% |
| 0.9 | 0% | 100% |

Guardrail sweep for hybrid (answerable kept % / unanswerable refused %), best = 0.65:

| Threshold | Answered | Refused |
|---|---|---|
| 0.4 | 100% | 0% |
| 0.425 | 100% | 0% |
| 0.45 | 100% | 0% |
| 0.475 | 100% | 0% |
| 0.5 | 100% | 12% |
| 0.525 | 100% | 25% |
| 0.55 | 100% | 38% |
| 0.575 | 100% | 50% |
| 0.6 | 100% | 62% |
| 0.625 | 93% | 75% |
| 0.65 | 85% | 88% |
| 0.675 | 70% | 88% |
| 0.7 | 56% | 88% |
| 0.725 | 41% | 88% |
| 0.75 | 19% | 88% |
| 0.775 | 7% | 100% |
| 0.8 | 4% | 100% |
| 0.825 | 0% | 100% |
| 0.85 | 0% | 100% |
| 0.875 | 0% | 100% |
| 0.9 | 0% | 100% |

Guardrail sweep for hybrid+rerank (answerable kept % / unanswerable refused %), best = 0.6:

| Threshold | Answered | Refused |
|---|---|---|
| 0.4 | 100% | 0% |
| 0.425 | 100% | 12% |
| 0.45 | 100% | 12% |
| 0.475 | 100% | 12% |
| 0.5 | 100% | 38% |
| 0.525 | 100% | 38% |
| 0.55 | 100% | 50% |
| 0.575 | 96% | 50% |
| 0.6 | 96% | 75% |
| 0.625 | 89% | 75% |
| 0.65 | 81% | 88% |
| 0.675 | 70% | 88% |
| 0.7 | 56% | 88% |
| 0.725 | 41% | 88% |
| 0.75 | 19% | 88% |
| 0.775 | 7% | 100% |
| 0.8 | 4% | 100% |
| 0.825 | 0% | 100% |
| 0.85 | 0% | 100% |
| 0.875 | 0% | 100% |
| 0.9 | 0% | 100% |

Misses:

| Retriever | Question | Why | Relevant chunk | Evidence score |
|---|---|---|---|---|
| bm25 | lex-payment | missing expected fact | rank 1 | 6.537 |
| bm25 | para-cheapest | refused | rank None | 0.000 |
| bm25 | para-okta | missing expected fact | rank None | 3.170 |
| bm25 | para-in-transit | missing expected fact | rank 7 | 3.090 |
| bm25 | para-europe | refused | rank None | 0.000 |
| bm25 | para-declined | missing expected fact | rank 2 | 2.219 |
| bm25 | para-compensated | refused | rank None | 0.000 |
| bm25 | para-smaller-plan | missing expected fact | rank 8 | 1.606 |
| bm25 | para-bill-copy | missing expected fact | rank 4 | 1.831 |
| bm25 | para-3am | refused | rank None | 0.000 |
| bm25 | para-bitcoin | missing expected fact | rank 1 | 2.041 |
| bm25 | none-trial | answered | rank None | 2.048 |
| bm25 | none-ceo | answered | rank None | 3.597 |
| bm25 | none-mobile | answered | rank None | 2.252 |
| bm25 | none-mongodb | answered | rank None | 2.736 |
| bm25 | none-weather | answered | rank None | 2.252 |
| vector | lex-payment | missing expected fact | rank 1 | 0.728 |
| vector | para-cheapest | missing expected fact | rank 2 | 0.676 |
| vector | para-okta | missing expected fact | rank 6 | 0.660 |
| vector | para-in-transit | missing expected fact | rank 6 | 0.657 |
| vector | para-europe | refused | rank 1 | 0.613 |
| vector | para-declined | missing expected fact | rank 1 | 0.741 |
| vector | para-compensated | missing expected fact | rank 4 | 0.633 |
| vector | para-smaller-plan | missing expected fact | rank 1 | 0.713 |
| vector | para-bill-copy | refused | rank 7 | 0.619 |
| vector | para-3am | missing expected fact | rank 2 | 0.691 |
| vector | para-bitcoin | missing expected fact | rank 1 | 0.719 |
| vector | none-ceo | answered | rank None | 0.762 |
| vector | none-mongodb | answered | rank None | 0.658 |
| hybrid | lex-payment | missing expected fact | rank 1 | 0.728 |
| hybrid | para-cheapest | missing expected fact | rank 2 | 0.676 |
| hybrid | para-okta | missing expected fact | rank 7 | 0.660 |
| hybrid | para-in-transit | missing expected fact | rank 6 | 0.657 |
| hybrid | para-europe | refused | rank 1 | 0.613 |
| hybrid | para-declined | missing expected fact | rank 1 | 0.741 |
| hybrid | para-compensated | missing expected fact | rank 4 | 0.633 |
| hybrid | para-smaller-plan | missing expected fact | rank 3 | 0.713 |
| hybrid | para-bill-copy | refused | rank 3 | 0.613 |
| hybrid | para-3am | missing expected fact | rank 2 | 0.691 |
| hybrid | para-bitcoin | missing expected fact | rank 1 | 0.719 |
| hybrid | none-ceo | answered | rank None | 0.762 |
| hybrid | none-mongodb | answered | rank None | 0.639 |
| hybrid+rerank | lex-payment | missing expected fact | rank 1 | 0.728 |
| hybrid+rerank | para-cheapest | missing expected fact | rank 1 | 0.676 |
| hybrid+rerank | para-okta | missing expected fact | rank 10 | 0.631 |
| hybrid+rerank | para-in-transit | missing expected fact | rank 4 | 0.657 |
| hybrid+rerank | para-europe | refused | rank 1 | 0.613 |
| hybrid+rerank | para-declined | missing expected fact | rank 1 | 0.741 |
| hybrid+rerank | para-compensated | refused | rank 4 | 0.601 |
| hybrid+rerank | para-smaller-plan | missing expected fact | rank 1 | 0.713 |
| hybrid+rerank | para-bill-copy | refused | rank 1 | 0.554 |
| hybrid+rerank | para-3am | missing expected fact | rank 2 | 0.691 |
| hybrid+rerank | para-bitcoin | missing expected fact | rank 1 | 0.719 |
| hybrid+rerank | none-ceo | answered | rank None | 0.762 |
| hybrid+rerank | none-mongodb | answered | rank None | 0.639 |
