# Part D — Support Assistant

## Ticket triage

- Zero-shot and few-shot prompts written in `prompts/`.
- Evaluation on 100 sampled tickets (seed 42).
- Deterministic stub / keyword rules used when no LLM is available.

## Retrieval

- Corpus size: 18 documents indexed as `<doc_id>: <text>`
- Hit Rate@3 (TF-IDF dense stand-in): 0.750
- Mean Reciprocal Rank: 0.654

## Guardrails

- Similarity threshold guard: chosen threshold 0.15 (demo)
- Input guard: keyword + simple heuristic level-2
- Output guard: mask emails, phones, card numbers; strip non-allowlisted links
- Harmful content policy table present in code comments / report.

## Evaluation

- Judge rubric with 5 dimensions written.
- Component-wise failure table can be generated from golden ranks.
