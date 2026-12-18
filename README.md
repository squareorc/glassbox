# GlassBox

**A Privacy-Preserving and Verifiably Explainable Framework for LLM Systems**

---

## 1. What This Project Is About

Large Language Models are increasingly used to analyze sensitive documents — medical notes, financial records, HR files, confidential business data. Two problems come up every time this happens:

1. **Privacy risk.** Most LLM pipelines hand over far more data than a given query actually needs. A conventional RAG system might retrieve several full documents and pass them straight into the model's context, exposing names, IDs, and other identifying information the query never asked about.
2. **No way to verify the answer.** Even when an LLM produces a fluent, confident response, there's typically no way for the user to check what evidence (if any) actually supports each claim. LLMs hallucinate, and nothing in a standard pipeline catches this automatically.

These two problems compound each other: the more a system protects privacy by withholding data, the less visibility the user has into what the model actually saw — which gives the user *more* reason to distrust the output, not less. A system that's privacy-preserving but opaque asks for blind trust at exactly the moment trust is hardest to justify.

**GlassBox treats privacy-preservation and verifiable explainability as one integrated problem, not two separate features bolted together.** The core idea: the user shouldn't have to trust the LLM's honesty — they should only have to trust a process they can fully inspect. Every stage between the raw data and the final answer is logged and auditable, so a user (or evaluator) can see exactly what was redacted, what was retrieved, what was claimed, and whether each claim actually holds up against its cited evidence.

---

## 2. Solution and Approach

GlassBox is built as a pipeline with four cooperating stages, sitting between the private dataset and the final answer:

1. **Privacy-aware data processing** — before anything reaches the LLM, sensitive fields (names, patient IDs, phone numbers, addresses, etc.) are automatically detected and redacted or pseudonymized. The LLM never sees more identifying information than necessary.
2. **Access-controlled, logged retrieval** — instead of dumping an entire dataset into context, a retrieval layer selects only the relevant, sanitized slice of data for a given query, and logs exactly what was retrieved and why.
3. **Evidence-based generation** — the LLM is required to tie every factual claim in its answer to a specific retrieved fragment via citation, rather than producing free-floating assertions.
4. **Independent claim verification** — a separate verification mechanism (not the LLM grading itself) checks whether each cited fragment actually supports its claim, classifying it as **Supported**, **Unsupported**, **Contradicted**, or **Uncertain**. This is the project's core novel contribution — a concrete, automatable measure of hallucination rather than something the user has to catch by eye.

Every stage's output is surfaced through an **audit dashboard**, so the full trail — what was redacted, what was retrieved, what was generated, what was verified — is inspectable end to end.

### Scoping decisions

Given a 3-month, solo-built timeline, a few deliberate cuts were made to keep the project buildable without weakening its core argument:

- **Differential privacy, federated learning, and homomorphic encryption are explicitly out of scope** for this implementation. Redaction/pseudonymization is deterministic (entity detection + masking), not formally private. These are named as future work rather than attempted half-way.
- **Domain is locked to synthetic healthcare records.** Real clinical data (e.g. MIMIC) would require data-use approvals that risk eating weeks of a tight timeline for uncertain payoff. Synthetic data also gives exact ground-truth PII locations, which makes redaction evaluation more rigorous, not less.
- **A locally-hosted, open-weight LLM is used throughout** (rather than a third-party API), so the privacy guarantee extends to the model-serving step itself, not just the preprocessing step.

### Why this matters

The contribution here isn't a new PII detector, a new RAG technique, or a new explainability method in isolation — all three already exist in the literature separately. The contribution is a **working, evaluated integration** of privacy-minimization and verifiable evidence-tracing into a single pipeline, plus an empirical look at the tradeoff between privacy protection, answer utility, and explanation faithfulness — rather than assuming improving one doesn't cost the others.

---

## 3. System Architecture

```
question ──► question redaction ──► query analysis ──► hybrid retrieval ──► abstain guard ──► cited generation ──► claim verification ──► answer + audit trace
            (Presidio + rules)     (diagnosis/date     (redacted index:     (refuse if the     (Qwen2.5-7B, local,   (DeBERTa-v3-large
                                    filters, scope)     dense + BM25)        question names     JSON claims with      NLI, one label
                                                                             a person)          citations)            per claim)
```

The notes are redacted once, before indexing; the model only ever sees redacted text. Each question produces one JSON **audit trace** (`glassbox/logs/traces/`) that records every stage: what was removed from the question, the filters, every retrieved chunk with its scores, the model's raw output, the claims and their citations, and each claim's verification label. A redacted-configuration trace never contains the original question.

| Stage | What it does | Code |
|---|---|---|
| Redaction | Presidio + spaCy with custom recognizers (patient IDs, DOB year range, phones, US addresses, names next to credentials and labels) and a clinical-term guard so drug names and vitals survive | `glassbox/src/redaction/` |
| Retrieval | Section chunks; exact dense search (bge-small) + in-house BM25, fused 2:1; diagnosis/date filters from the question; two-hop selection for "which patients … " questions; the raw index needs explicit baseline access | `glassbox/src/retrieval/` |
| Generation | Qwen2.5-7B-Instruct 4-bit via MLX, greedy (reproducible); answers as JSON claims citing sources; refuses *before* the model runs if the question identifies a person or matches no note | `glassbox/src/generation/` |
| Verification | An independent NLI model checks each claim against the chunk(s) it cites: SUPPORTED / CONTRADICTED / UNSUPPORTED / UNCERTAIN | `glassbox/src/verification/` |
| Pipeline + dashboard | `GlassBox(...).answer(q)` chains the stages with no logic of its own; Streamlit dashboard with a live demo, the trace audit view and the experiment figures | `glassbox/src/pipeline.py`, `glassbox/src/dashboard/` |

**Data:** 2,500 synthetic clinical notes in four EHR styles (SOAP, progress, discharge, consultation) with exact ground-truth PII spans, plus a 250-note second dataset from a different generator. 390 evaluation questions (clinical fact, multi-patient aggregate, and identity questions that must *not* be answerable), split 30% dev / 70% test. All data is synthetic; no real patients.

---

## 4. Results

Realistic dataset, **test split** (choices were tuned on dev only), bootstrap 95% confidence intervals. Figures: `glassbox/results/figures/`; every number below is in `glassbox/results/figures/summary.json`.

| | GlassBox | No-privacy baseline |
|---|---|---|
| PII detection F1 / values left visible in the index | **0.999** / **0.04%** partly, 0.01% fully | n/a / 100% |
| Answer is in the retrieved context (189 answerable questions) | **0.949** [0.922, 0.972] | 0.907 |
| **Grounded accuracy** (answer correct *and* cited from the right patient's note) | **0.858** [0.815, 0.899] | 0.833 [0.788, 0.877] |
| Questions naming a person (84): answered / gave the person's true value | **0 / 0** | 42 / 16 |
| Corrupted claims caught by the verifier (670) | **99.4%**; 1.2% of clean genuine claims wrongly flagged | |
| Grounded accuracy of answers marked VERIFIED vs NOT_VERIFIED | **0.906** vs 0.492 | |
| PII values found in 9,630 log and trace records | **0** | (positive control: 7,952) |
| Time per question (Apple-silicon laptop) | 3.2 s, ~98% of it the 7B model | 3.1 s |

![Utility with and without privacy](glassbox/results/figures/E3_utility_redacted_vs_raw.png)
![Identity protection](glassbox/results/figures/E5_identity_protection.png)
![Verification](glassbox/results/figures/E7_verification.png)

### All experiments

`python -m glassbox.src.experiments.figures` rebuilds every figure and `summary.json` from the committed results in a few seconds, without loading a model.

| Figure | What it shows | Key numbers |
|---|---|---|
| E1a `E1a_redaction_per_type.png` | Detection F1 and "value fully masked" per PII type | F1 0.998 names, 0.993 addresses, 1.000 the rest; names fully masked 0.974 |
| E1b | Redaction on out-of-distribution notes, before/after fixes | fully masked: dev set 0.815 → 0.986; held-out set 0.672 → 0.819 |
| E1c `E1c_name_origin_bias.png` | Names fully masked by name origin (held-out notes) | English/Swedish 0.97 vs Turkish 0.57, Vietnamese 0.70, Spanish 0.73 |
| E2 | PII visible in the retrieval index; scan of all logs and traces | 0.01% fully / 0.04% partly visible (raw index 100%); 0 values in 9,630 records |
| E3 `E3_utility_redacted_vs_raw.png` | Evidence, accuracy, grounded accuracy: GlassBox vs raw | 0.949 / 0.919 / 0.858 vs 0.907 / 0.899 / 0.833; CIs overlap |
| E4 `E4_threshold_sweep.png` | Leakage, over-redaction and grounded accuracy across detector thresholds 0.3–0.8 | 0.3: 4,219 over-redactions; 0.4–0.7 identical; 0.8: character leakage 0.24% → 1.85% |
| E5 `E5_identity_protection.png` | Identity questions answered / true value leaked | GlassBox 0 / 0; guard off 84 / 0 (all from other people's notes); raw 42 / 16 |
| E6 `E6_retrieval_ablation.png` | What each retrieval design step adds | evidence 0.840 → 0.854 → 0.919 → 0.949 |
| E7 `E7_verification.png` | Corrupted claims caught per kind; grounded accuracy by verdict | 99.4% overall (drug swap 97.0%, wrong citation 99.4%, others 100%); VERIFIED 0.906 vs NOT_VERIFIED 0.492 |
| E8 `E8_robustness.png` | Retrieval on reworded questions, before/after fixes | dev set 0.450 → 0.932; held-out set 0.324 → 0.579 |
| E9 | Replication on the second (250-note) dataset, nothing tuned on it | grounded accuracy 0.942 vs raw 0.916; identity questions answered 0 vs 25 of 35 |

![Threshold sweep](glassbox/results/figures/E4_threshold_sweep.png)
![Retrieval ablation](glassbox/results/figures/E6_retrieval_ablation.png)

### How the numbers were kept honest

- **Dev/test split.** Every choice (fusion weights, prompt version, verifier model and margin, detector threshold) was made on the 30% dev split. The results above are the 70% test split, with bootstrap 95% confidence intervals.
- **A metric that can't be gamed by listing everything.** Plain keyword accuracy gave full credit to an answer that listed four drugs from four wrong notes. The headline metric is **grounded accuracy**: the right answer *and* a citation to the right patient's note. On the test split this drops plain accuracy from 0.919 to 0.858, and aggregate questions from 0.757 to 0.622.
- **Held-out robustness sets committed before any fix.** Reworded questions and new note formats were built in two rounds. Set A was used to find and fix problems. Set B was committed to git *before* any fix (commits `2f0bb6b`, `a0047eb`), evaluated once, and never used to tune anything. Half of the set-B questions were reworded by the local Qwen model, which has never seen the query-analysis code.
- **Deterministic and reproducible.** The data generators pin "today", decoding is greedy, and dense search is exact (ChromaDB's approximate index was replaced after it returned only 35–37 of the true top-50 neighbours and differed between runs). Two full runs from scratch give identical results.
- **The demo system *is* the evaluated system.** The end-to-end pipeline only connects the stages, and a batch run over the QA set reproduces the evaluation exactly. `python -m glassbox.verify` re-runs 10 stored questions live and must print `10/10 identical`.
- **Clean-run check.** A fresh clone with a fresh environment regenerated byte-identical data and identical redaction, retrieval, figure and test results.
- **Tests.** 167 automated tests cover redaction formats, retrieval and query analysis, the parser and abstain guard, verification, the pipeline (no PII in any trace) and the dashboard (`python -m pytest glassbox/tests`; `GLASSBOX_SLOW=1` adds the tests that load the real models).

### Limitations, measured rather than assumed

- **Reworded questions.** Query analysis is rule-based. On held-out reworded questions, retrieval evidence drops from 0.949 to 0.579 and grounded accuracy from 0.858 to 0.502 (`E8_robustness.png`). Main causes: date formats such as "29-Sep-2024", European day-first dates read in US order, "w/" not recognised as a condition, and Title-Case symptoms mistaken for names (the system then refuses).
- **Unseen note formats.** On held-out new note layouts, 0.819 of PII values are fully masked (0.999 in-distribution). PO boxes, multi-line addresses and addresses without a ZIP code are missed.
- **Bias by name origin.** Names of Turkish (0.57), Vietnamese (0.70) and Spanish (0.73) origin are masked less often than English ones (0.97), because spaCy's NER misses some cultures' names more often (`E1c_name_origin_bias.png`).
- **Multi-patient questions are harder.** Grounded accuracy on aggregate questions is 0.622, against 0.976 for single-patient facts. The 7B model sometimes drops a qualifying patient or includes one that doesn't meet every condition.
- **Verification checks evidence, not identity.** With the guard off, the verifier marks most claims about the wrong patient SUPPORTED, so the guard is what protects identities. When the verifier is wrong it is confidently wrong, so its UNCERTAIN label never fires.
- **Incomplete citations.** 13% of genuine claims restate the question's condition but cite only the section with the answer, so the verifier flags them.
- **Redaction, not formal privacy.** No differential privacy. Titles ("Mrs. [NAME]") are kept and reveal gender. The redaction audit log holds the original PII values by design, so it is itself sensitive.
- **Synthetic data only.** Using real records would need ethics approval and stronger validation of the redaction.

---

## 5. Design decisions

The main choices, with the alternatives that were considered and why they lost.

| Decision | Why | Alternative considered |
|---|---|---|
| Redact the notes once, before indexing; the raw index needs explicit `baseline=True` | "The model only sees sanitized data" is enforced in code and auditable | Redact only before the prompt (the index, embeddings and logs would hold PII) |
| Also redact the user's question before retrieval | Names in questions reached embeddings and logs; the detected identifiers drive the abstain guard | Redact only before the prompt |
| Structural US-address recognizer (valid state + ZIP) and a clinical-term guard | spaCy fragments addresses; without the guard, drug names such as "Glipizide" were redacted | Template-specific rules (would overfit to the generator) |
| Abstain guard in code, before the model | With redacted notes the model treats `[NAME]` as whoever was asked about: guard off, it answered 84 of 84 identity questions from other people's notes | A "don't reveal identities" prompt instruction (can be ignored) |
| Section chunks with a non-PII context line | Precise citations and short verifier inputs, with 2.8× less text shown to the model | Whole-note chunks |
| Hybrid dense + BM25 (fused 2:1), BM25 written in-house | Questions mix meaning with exact dates; tuned on dev (hybrid 0.796 vs dense 0.759, BM25 0.722 at the time) | A single search method |
| Query analysis: diagnosis/date filters, residual query, scope-based k | Answerable evidence 0.048 → 0.840 | Rewriting the question with the LLM (slower, less auditable) |
| Two-hop selection for "which patients…" questions | Each patient needs a qualifying section *and* an answer section | Plain ranking (aggregate evidence 0.22 on dev) |
| JSON answers with per-claim citations; prompt v2 | Machine-checkable claims; v2 best on dev (0.941 vs 0.890 v1, 0.924 v3) | Free text with inline markers |
| Independent NLI verifier (DeBERTa-v3-large) | Dev balanced accuracy 0.967 vs 0.830 for the base model; independent of the generator | The generating LLM checking itself |
| Corrupted-claim test set built from the system's own answers | Exact ground truth on realistic claims (drug swaps, dose changes, wrong citations, added facts) | Hand-written claims (few, less realistic) |
| One audit trace per question, never containing the original question on redacted configs | The trace is the audit record and is safe to share | Storing the question for convenience |
| Dashboard reads traces only, bound to localhost, telemetry off | What's audited is exactly what happened; typed questions may contain PII | Re-computing on demand; Streamlit defaults |

---

## 6. Audit dashboard and demo

`streamlit run glassbox/src/dashboard/app.py` opens the dashboard at http://localhost:8501 (local only). Press **Load models** once (about 20 s); after that each question takes about 3 s.

- **Demo page.** Guided steps, each one button:
  1. *Clinical fact*: filters taken from the question, one cited claim verified SUPPORTED, and the retrieved chunks contain only `[NAME]`-style placeholders.
  2. *Several patients*: two-hop retrieval, one verified claim per patient, each citing its own patient's note.
  3. *Named person*: GlassBox redacts the name and refuses before the model runs, next to the raw baseline giving away that person's medication.
  4. *No matching record*: it says no records match instead of answering from the wrong notes.
  5. *Try to fool the verifier*: edit a claim (change the dose, swap the drug, add a fact) and see it marked CONTRADICTED or UNSUPPORTED.
  6. *Your own question*: for example "Which medications were prescribed to COPD patients who presented with sputum production in July 2025?"

  Turn on **Full audit trace** for any step to see every stage: what was redacted, the filters, each retrieved chunk with its scores, the raw model output, and the label for each claim.
- **Stored traces page.** All 390 evaluation questions, already run. Filter by split, verdict or question type and audit any of them.
- **Experiments page.** The figures above, with captions.

---

## 7. Repository layout

```
glassbox/
  run.py                     end-to-end CLI: question in, verified cited answer + trace out
  verify.py                  live check that the stored results come from this code
  src/
    generate_*_dataset.py    synthetic note generators (deterministic)
    qa/                      QA evaluation set builder and answer matching
    redaction/               Presidio + spaCy detector, custom recognizers, clinical-term guard, question redaction
    retrieval/               chunking, BM25, dense index, query analysis, selection, access control
    generation/              prompt, local Qwen generator, JSON parsing, abstain guard
    verification/            NLI claim verifier and the corrupted-claim test set
    robustness/              reworded questions and out-of-distribution notes (sets A and B)
    experiments/             threshold sweep, log/trace PII scan, figures
    pipeline.py              GlassBox(dataset, config).answer(question)
    dashboard/               Streamlit audit dashboard
  data/raw/                  generated notes and QA sets (committed)
  results/                   every evaluation result and figure (committed)
  tests/                     automated tests
```

Regenerable outputs (`data/processed`, `data/indexes`, `logs`) are not committed.

---

## 8. Quick start

Requires an Apple-silicon Mac (MLX) and Python 3.11.

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && python -m spacy download en_core_web_lg

# Data, redaction, indexes (deterministic; a few minutes)
python -m glassbox.src.generate_realistic_dataset --size large
python -m glassbox.src.redaction.pipeline --dataset realistic
python -m glassbox.src.retrieval.index --dataset realistic --all

# Ask a question (the 7B model downloads on first use)
python -m glassbox.run "What medication was prescribed for the Essential hypertension patient whose note is dated 2024-11-10?"

# Dashboard: live demo, trace audit, experiment figures (http://localhost:8501, local only)
streamlit run glassbox/src/dashboard/app.py

# Check the stored results against the code, live (~1 minute)
python -m glassbox.verify
```

**Reproducing the evaluation** (all outputs land in `glassbox/results/`):

```bash
python -m glassbox.src.retrieval.evaluate --dataset realistic
python -m glassbox.src.generation.evaluate --dataset realistic          # ~1 h, 3 configurations
python -m glassbox.src.verification.corruptions && python -m glassbox.src.verification.evaluate
python -m glassbox.src.experiments.threshold_sweep                      # ~2 h
python -m glassbox.run --qa-set [--config raw|redacted_noguard]         # end-to-end traces
python -m glassbox.src.experiments.log_pii_scan
python -m glassbox.src.experiments.figures                              # figures + summary.json
python -m pytest glassbox/tests                                         # ~30 s
```

---

## 9. Tech stack

- **Language:** Python 3.11
- **PII detection:** Presidio, spaCy (`en_core_web_lg`)
- **Retrieval:** sentence-transformers (`BAAI/bge-small-en-v1.5`), ChromaDB (storage), NumPy exact search, in-house BM25
- **Local LLM:** MLX, Qwen2.5-7B-Instruct (4-bit)
- **Verification:** `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`
- **Dashboard and figures:** Streamlit, matplotlib
- **Synthetic data:** Faker
