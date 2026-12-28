# v2 architecture (design draft, Dec 23, 2026)

Goal: **best accuracy**. Latency is secondary (the manual alternative takes an expert 1–2 days).
All choices below are tuned on `dev` only. Every change has an ablation that tests it.

## 1. What the v1 numbers tell us (B6, stored outputs, **dev**, n=200, 5 missing count as misses)

| Level | Hit (true prefix in returned set) | Lost at this level |
|---|---|---|
| 2 digits (chapter) | 0.880 | 0.120 |
| 4 digits (heading) | 0.760 | 0.120 |
| 6 digits (subheading) | 0.645 | 0.115 |
| 10 digits (national) | 0.570 | 0.075 |

Note: the first draft of this section (Dec 23) used the B6 **test** numbers, which show the same pattern
(0.865 / 0.740 / 0.614 / 0.551). Design motivation must come from dev only, so this table now uses dev.

- Errors happen at **every** level, not only at the end.
- Hit@1 is only 0.255, but HitRate is 0.570 (dev): **the ranking is weak.** v1 ranks by cosine score only and ignores the LLM (plan 6.1, issue 5).
- The returned set is large: mean 9.1 codes (dev), maximum 50 (includes the Node 5 unfiltered fallback).

Facts about the 2022 code tree (from `processed/reference/codes.csv`):
- 1,228 headings. Codes per heading: median 5, p95 32, maximum 298.
- Codes per 6-digit group: median 1, maximum 72.
- Heading explanations: median 2,100 characters, maximum 28,000.
- **So the full subtree of one heading fits in one prompt.** No retrieval is needed below the heading level.

## 2. The v2 pipeline

```
query
 ├─ 1. Query analysis (LLM): product, material, function, processing state, form;
 │     customs-style rewrite; 3–5 candidate headings from model knowledge
 ├─ 2. High-recall candidates: hybrid retrieval (BM25 + dense, several query views)
 │     at code level AND heading level + headings from step 1 → top-N headings
 ├─ 3. Expert examples: nearest pairs from the correction split (shown as examples)
 ├─ 4. Heading decision (reasoning LLM): headings + their notes + explanations,
 │     applied by the General Rules of Interpretation → ranked headings (beam of 2–3)
 ├─ 5. Code decision inside each beam heading: the full subtree (all 10-digit codes)
 │     → LLM picks and ranks 10-digit codes (national level decided on Uzbek names)
 ├─ 6. Verification: check the top codes against exclusion notes; codes must exist in 2022 list
 └─ 7. Final ranking + set size from confidence (agreement of samples), calibrated on dev
```

## 3. Changes from v1, and why

| # | v1 | v2 | Why (evidence) | Ablation |
|---|---|---|---|---|
| 1 | Dense search only, one query, top-30 codes | Hybrid BM25 + dense, several query views, code and heading level, plus LLM-proposed headings | Brand names, model numbers and technical terms need exact match. 12% of v1 dev items are already lost at the chapter level: the right area never reaches the LLM. Recall@N on dev decides N. | dense only; no LLM headings |
| 2 | LLM filters (permitted / forbidden), then a second vector search picks codes | LLM **navigates the tree**: heading first, then the full subtree | The heading subtree is small (median 5 codes), so the LLM sees every option. No second search can miss the right code. Removes the Node 5 unfiltered fallback. | flat selection (= B5) |
| 3 | Notes and explanations as long chunks (up to 80,000 characters), per chapter | Only the notes and explanations of the candidate headings, with their section and chapter notes | Less noise and lower cost per call. The rules that matter are the ones for the competing headings. | no notes; no explanations |
| 4 | gpt-4o, no reasoning | Reasoning model for steps 4–5 | Classification is legal rule application (GRI 1–6, exclusion notes). Reasoning is the main expected gain. | non-reasoning model (model comparison) |
| 5 | One path: an early wrong filter is final | Beam of 2–3 headings | 12% of v1 dev items are lost at the heading level. A beam keeps the second choice alive. | beam = 1 |
| 6 | Final order = cosine score | LLM ranks the codes; confidence from agreement of several samples (self-consistency) | Hit@1 0.255 vs HitRate 0.570 (dev): the right code is often in the set but not on top. | 1 sample; cosine order |
| 7 | Dynamic-k from filtering (mean 9.1 codes on dev) | Set size from confidence, threshold calibrated on dev for a target HitRate | A user needs a short set. Calibration makes the HitRate vs set size trade-off explicit (report the curve). | fixed k = 1, 3, 5 |
| 8 | Self-learn index: overrides, filled with unverified uploads (leaked) | Correction split only (300 verified pairs), shown as labeled examples, never as forced answers | The v1 index leaked answers (0.960 vs 0.550). Examples help the LLM with client-specific wording. | no examples |
| 9 | Regex JSON, 5 retries, LLM does conflict resolution | Native JSON schema; code checks that every code exists in the 2022 list and in the candidate set; deterministic rules in code | Removes silent failures (8-digit codes, codes with spaces). | — (engineering) |
| 10 | Sequential calls | Parallel beams and samples; prompt caching for notes | Latency is secondary, but parallel calls cost nothing in accuracy. | — |

Optional, decided by results on dev:
- **Web search tool** in step 4 (only if B8 shows that the web helps; log URLs for the leakage check).
- **Agentic variant**: the LLM calls tools itself (search, read notes, read explanations). Compare with the fixed pipeline.
- **Fine-tuned retriever or reranker**, if the client sends the large declaration archive.

## 4. What must be measured on dev before the build is frozen
1. Recall of the true heading in the top-N headings (N = 5, 10, 20, 30) for each retrieval setup. Target: ≥ 95%.
2. Heading accuracy of step 4 alone, with and without notes/explanations, for 2–3 models.
3. Accuracy inside the subtree (step 5) when the heading is right.
4. Cost and tokens per query (50-query check, rule 4), before any full run.

## 5. Open questions for the owner
- Budget per full test run (739 queries). This decides the model for steps 4–5 and the number of samples.
- Should v2 ask for missing attributes (material, use)? In offline evaluation it cannot ask, so it would return the open questions next to the codes.
