# ConvFinQA Assignment — Technical Report

## 1. Approach

### Architecture Overview

The system is a LangGraph-powered conversational agent designed for multi-hop numerical reasoning over financial documents. The pipeline is intentionally linear:

```
START → retrieve_context → generate_answer → END
```

**Key design decisions:**

- **Context selection over retrieval**: Rather than a vector retrieval step per question, the full document context for a selected record is passed directly into the agent state. This avoids retrieval noise on a benchmark where the correct context is known.
- **Stateful conversation history**: Each Q&A pair is appended to a `history` list in the agent state. On every subsequent question, the full history is injected into the prompt, enabling multi-hop reasoning where Q2 can reference the answer from Q1.
- **Tool-augmented LLM**: The agent uses `gpt-4o-mini` at temperature 0 bound to five calculator tools (`add`, `subtract`, `multiply`, `divide`, `percentage_change`). The LLM decides when to invoke tools; arithmetic is never performed in the model's head.
- **Two-pass generation**: If tools are called, a second LLM pass is made with the tool results appended to the message history to produce the final answer. If no tools are needed, the first pass suffices.

---

## 2. Results

### Baseline Run (before prompt improvements)

| Metric | Value |
|---|---|
| Records evaluated | 50 |
| Total questions | 185 |
| Correct answers | 126 |
| **Overall accuracy** | **68.1%** |
| Exact matches | 105 |
| Numerical matches | 122 |

### Updated Run (after prompt improvements)

| Metric | Value |
|---|---|
| Records evaluated | 50 |
| Total questions | 185 |
| Correct answers | 131 |
| **Overall accuracy** | **70.8%** |
| Exact matches | 106 |
| Numerical matches | 128 |

*Note: An intermediate run with explicit rule-based prompt instructions 
dropped accuracy to 60.5%, confirming that few-shot examples outperform 
abstract rules for formula selection.*
---

## 3. Failure Analysis

Systematic analysis of the first 10 failure cases revealed three distinct bug categories:

### 3.1 Division Order Error (Ratio Questions)

**Affected questions:** 2 of 10 sampled failures

**Pattern:**
- Q: *"how much did X represent in relation to Y?"*
- Expected: `4` — Got: `0.25` (exact inverse: `1/4`)
- Expected: `14` — Got: `0.0714` (exact inverse: `1/14`)

**Root cause:** The LLM was computing `B/A` when the question asked for `A/B`. The phrase "in relation to" was being interpreted ambiguously — the model treated the second noun as the numerator.

**Fix:** Explicit ratio rules added to system prompt:
> *"A in relation to B" means divide(A, B) — A is numerator*

---

### 3.2 Percentage Share vs. Percentage Change Confusion

**Affected questions:** 1 of 10 sampled failures

**Pattern:**
- Q: *"what percentage of undeveloped acres were in the US in 2018?"*
- Expected: `12.6%` — Got: `-87.4%`

**Root cause:** The model applied a percentage *change* formula `(new - old) / old × 100` when the question asked for a percentage *share* `part / whole × 100`. Both question types use the word "percentage" — without explicit disambiguation, the model defaulted to the more common financial formula.

**Fix:** Explicit formula selection rules added to system prompt distinguishing share vs. change.

---

### 3.3 Conversational Context Loss (Pronoun Resolution)

**Affected questions:** 5 of 10 sampled failures — the largest single category

**Pattern:**
- Q: *"and in the previous year, what was the decline?"* → `I cannot find this in the context`
- Q: *"what was it in 2015?"* → returns wrong entity
- Q: *"and what is that in billions?"* → uses wrong base value

**Root cause:** Multi-turn questions with pronouns ("it", "that", "this") or implicit references ("the previous year") require the agent to resolve the referent from prior turns. The history injection approach works when the LLM can infer the reference, but fails on indirect or implicit chains.

**This is the hardest category to fix** — it requires robust coreference resolution across turns. The current architecture passes full history but the LLM occasionally fails to make the connection, particularly when the reference spans two or more prior turns.

**Partial mitigation considered:** Prompt instruction to explicitly re-state the resolved entity before computing — not implemented due to time constraints.

---

### 3.4 Unit Scale Mismatch

**Affected questions:** 1 of 10 sampled failures

**Pattern:**
- Q: *"what was the aggregate fair value?"* (context implies millions)
- Expected: `37.8` — Got: `37800000`

**Root cause:** The agent returned the raw number from the document without normalising to the unit scale stated in the question ("in millions").

**Fix:** Unit normalisation rule added to system prompt.

---

## 4. What Worked Well

- **Tool use reliability**: The LLM consistently called calculator tools for arithmetic rather than computing in-context. No hallucinated arithmetic was observed in the passing cases.
- **Single-turn numerical questions**: High accuracy on straightforward lookup-and-compute questions (Single_ records) where no conversational chaining is needed.
- **Temperature 0 determinism**: Consistent, reproducible outputs — important for a benchmark evaluation.
- **History injection for simple follow-ups**: Simple follow-up questions ("what about 2017?") were resolved correctly using the injected history.

---

## 5. What I Would Do With More Time

1. **Coreference resolution layer**: Add a pre-processing step that explicitly resolves pronouns and implicit references in each question before passing to the LLM — e.g. rewrite "what was it in 2015?" to "what was [the aggregate fair value of outstanding fuel hedges] in 2015?" using the prior turn context.

2. **Chain-of-thought scratchpad**: Force the LLM to emit a reasoning trace before the final answer. This would surface formula selection errors early and allow validation.

3. **Unit extraction from question**: Parse the unit scale from the question ("in millions", "in billions") and apply normalisation to the tool result before returning.

4. **Retrieval augmentation for Double_ records**: Double_ records span two documents. A retrieval step per question (rather than fixed context) could improve coverage for cross-document multi-hop questions.

5. **Evaluate on full 421 records**: The 50-record sample is sufficient for development but a full-dataset run would give a statistically robust accuracy figure.

---

## 6. Dependencies & Reproducibility

```
Python        3.13
LangGraph     (see pyproject.toml)
LangChain     (see pyproject.toml)
OpenAI        gpt-4o-mini
```

To reproduce:
```bash
uv run python src/evaluation/metrics.py
```

Results written to stdout. Evaluated on first 50 records of the ConvFinQA dataset (421 total).