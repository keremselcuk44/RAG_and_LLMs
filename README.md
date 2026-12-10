# RAG vs. vanilla generation on codebase-specific questions — code, data, and reanalysis

This repository accompanies the paper *Retrieval-Augmented Code Documentation with Open-Weight LLMs on
Codebase-Specific Questions: Gains, Refusals, and Judge Leniency*. It contains the pipeline, the frozen
analysis plan, all model outputs of the main run and of the post hoc rerun (Amendment 6), the reanalysis
scripts that produce every number in the paper, and the exploratory labels.

Three 4-bit-quantized open-weight models (DeepSeek-Coder-6.7B, Llama 3 8B, Qwen2.5-Coder-7B, served by
Ollama on Kaggle) answer 56 questions about three codebases with and without retrieval, and each model
also judges all answers.

| System | Version | Questions | Corpus |
|---|---|---|---|
| Kubernetes, API Priority and Fairness | v1.32.0 (`70d3cc9`) | 24 | 87 files, 5 flowcontrol subtrees |
| urllib3, Retry | 2.8.0 (`b1d30ab`) | 12 | 34 files, `src/` |
| PayApp (private .NET MAUI app) | `4acb12b` | 20 | 86 files; identified by its SHA-256 content hash only |

## Repository layout

| Path | Contents |
|---|---|
| `PREREGISTRATION.md` | Frozen analysis plan and Amendments 1–7 (**in Turkish**; English summary below) |
| `preregistration/lock.json` | Machine-readable lock: model digests, corpus hashes, prompt hashes, configuration, amendment log |
| `manifests/` | Corpus manifests (file lists and content hashes) |
| `queries/`, `gold/` | Question sets with reference answers; frozen gold-file labels |
| `config/`, `core/`, `generation/`, `evaluation/`, `reporting/` | Pipeline code (retrieval, generation, rubric judge, RAGAS, refusal rule, provenance checks) |
| `compare_models.py`, `run_ragas_eval.py`, `run_retrieval_eval.py`, `analyze_bias.py`, `main.py` | Entry points used by the notebook |
| `kaggle/rag_full_run.ipynb` | Notebook of the main run (outputs are in `outputs/main_run/`, not in the notebook) |
| `kaggle/rag_amendment6.ipynb`, `run_vanilla_prefixed.py`, `chunk_counts.py` | Post hoc rerun with a codebase prefix and chunk counts (Amendment 6) |
| `outputs/main_run/<system>/` | All outputs of the main run (see below) |
| `outputs/amendment6/` | Outputs of the prefixed vanilla rerun and the chunk counts |
| `reanalysis/` | Scripts that produce the statistics, tables, and figures of the paper (`analysis.py`, `analysis2.py`, `prefix_kt.py`, `round7.py`, `figs_pil.py`) |
| `reanalysis/out/` | Their outputs, as used in the paper |
| `reanalysis/labels/` | Exploratory, LLM-assisted labels (refusal audit, span-level check) |
| `validation/combined_2026-10-26/` | **Development data from before the plan was frozen** (see below) |
| `ROOT_CAUSE_REPORT.md` | **Development log in Turkish** (see below) |
| `rapor.md`, `rapor.html` | **Development artifact, not used in the paper** (an early single-model report; its latency and ROUGE-L values are not comparable with the paper) |

### `outputs/main_run/<system>/`

| File | Contents |
|---|---|
| `results_generations.csv` | One row per question × generator: RAG and vanilla answers, refusal flags, retrieved contexts, prompt sizes |
| `judge/results_evaluated.csv` | Rubric scores (1–5) of every answer by every judge (over the three systems: 504 judgments per condition, 1,008 in total) |
| `judge/results_judged_by_<model>.csv` | The same, per judge |
| `ragas/results_evaluated.csv` | RAGAS faithfulness, answer relevancy, context precision, and ROUGE-L per answer and critic |
| `retrieval_<system>_{minilm,bge}.json`, `retrieval_metrics.json` | Retrieval metrics against the gold files (Table X); `bge` is the retrieval-only ablation |
| `env.json`, `corpus_manifest_<system>.json` | Runtime environment (GPU, Ollama version, model digests, package versions) and corpus hash of the run |

urllib3 additionally contains `ragas/results_evaluated.before_fill_cp.csv` and `ragas/cp_filled.csv`
(the context-precision values filled under Amendment 4).

**PayApp contexts.** PayApp's source code is not public. In all PayApp files, every retrieved context is
reduced to its header (`[n] FILE: <path>`) followed by `<content withheld …>`. Questions, references,
answers, scores, gold labels, file paths, and ranks are complete.

Not included: intermediate `.partial.csv` checkpoints (identical to the final files), the per-run HTML
reports, and the Ollama server logs.

### `outputs/amendment6/`

`<system>/vanilla_prefixed.csv` holds, for each question and generator, the prefix, the prefixed vanilla
answer, its refusal flag, and the scores of the three judges. `<system>/env.json` records the runtime, and
`chunk_counts.json` the parent and child chunk counts reported in Table II.

## Reproducing the numbers in the paper

Requirements: Python 3.11+, `numpy`, `pandas`, `scipy`, and `pillow` (figures only). No model is run.

```bash
# from the repository root
cd reanalysis/out
python ../analysis.py      # writes results.json
python ../analysis2.py     # reads and extends results.json; writes the CSVs below
cd ../..
python reanalysis/prefix_kt.py   # Amendment 6; writes reanalysis/out/prefix_kt.json
python reanalysis/round7.py      # Amendment 7; writes reanalysis/out/round7.json (about 30 s)
python reanalysis/figs_pil.py    # Figures 1-3 (Times New Roman; falls back to Liberation/DejaVu Serif)
```

`analysis.py` and `analysis2.py` take about five minutes. Run on the files in this repository, they
reproduce `reanalysis/out/results.json`, `answers_scored.csv`, `refusal_audit.csv`, and `span_check.csv`
exactly, and `prefix_kt.py` reproduces `prefix_kt.json` exactly. The PayApp key-term columns of
`span_check.csv` need the withheld context text; `analysis2.py` therefore keeps them from the released file.

Table and figure numbers refer to manuscript version 8.

| Paper | Source |
|---|---|
| Table II (chunk counts) | `outputs/amendment6/chunk_counts.json` |
| Table VI, pre-specified project summaries (excl. vanilla refusals) | `outputs/main_run/*/judge/primary_table_model.csv` (per model); `round7.json["primary_excl"]` (project summaries with CIs); raw differences in `results.json["delta"]` |
| Table VII | `analysis.py` → `results.json["delta"]` |
| Table VIII | `prefix_kt.py` → `prefix_kt.json["table7"]`; exact tests and Holm in `round7.json["prefix_tests_model"]`, `["prefix_tests_pooled"]` |
| Table IX, PayApp file split | `round7.json["dev_sensitivity"]`, `["payapp_file_split"]`; development questions in `reanalysis/out/dev_questions.json` |
| Table X | `outputs/main_run/<system>/retrieval_<system>_{minilm,bge}.json`; intervals in `round7.json["retrieval_ci"]` |
| Table XI, Fig. 2 | `reanalysis/labels/span_classification.csv`; counts in `results.json["span"]`, `["fig1"]`, `["rank_cmp"]` |
| Table XII | `results.json["agreement"]` |
| Table XIII | `results.json["keyterm"]`; prefixed columns from `prefix_kt.json["table"]`; Holm in `round7.json["keyterm_holm"]`; without file names in `["keyterm_no_filenames"]`; key terms in `key_terms.csv` |
| Table XIV | `results.json["selective"]` |
| Tables XV, XVI, XX | RAGAS values in `outputs/main_run/*/ragas/`; `results.json["cp_critic"]`, `["ragas_inter"]` |
| Table XVII | `results.json["mats"]` |
| Table XVIII | bias(G): `results.json["decomp"]`; leniency and δ_G: `round7.json["self_effects"]`; pooled δ: `results.json["delta_model"]` |
| Fig. 3, ten-question subsets | `results.json["fig2"]`; `round7.json["subsets_8_vs_10"]` |
| Refusal audit (Section IV-D) | `reanalysis/labels/refusal_audit_labels.csv`; `results.json["refusal_counts"]` |
| Partial credit for generic answers (Section IV-D) | `results.json["payapp_van"]`, `["kt_validity"]` |

### Exploratory labels (`reanalysis/labels/`)

Both label sets were proposed with an LLM assistant and **were not independently verified** by the author or
a second annotator; the paper treats the related findings as exploratory.

* `span_classification.csv` — the 25 RAG refusals given with a gold file in context: rank of the first gold
  context, whether the retrieved gold chunks contained the complete answer, part of it, or none of it, and
  what they contained (Table XI; the paper does not use these labels for any conclusion).
* `refusal_audit_labels.csv` — the 72 answers flagged by the refusal rule (Appendix C). 67 are outright
  refusals; 5 decline and then add generic statements without codebase-specific facts. These 5 are the
  flagged answers with a mean judge score above 1 (1.33–2.00); the label column records this split.

## The analysis plan in brief (English summary of `PREREGISTRATION.md`)

The plan was frozen in this version-controlled repository before the main run; it was not registered with a
public, time-stamped registry.

* **Pipeline (§3).** all-MiniLM-L6-v2 embeddings; child chunks 300/50 characters for search, parent chunks
  800/100 returned as context; top-10 child chunks; a path header (`// file: <path>`) in every chunk; every
  context labeled `[n] FILE: <path>`; no hybrid BM25; MAUI template folders `Platforms/` and `Properties/`
  excluded.
* **Embedding decision (§3).** bge-base-en-v1.5 was not adopted. The reasons recorded are: under the
  frozen manual gold labels its gold-file recall on PayApp was lower (0.750 vs. 0.850 for MiniLM), it was
  equal on Kubernetes and urllib3, and its only consistent gain was MRR; and, in an end-to-end development
  comparison on five PayApp questions (generator Qwen2.5-Coder, two judges), the RAG–vanilla gain was
  +0.30 with bge against +1.00 with MiniLM (`ROOT_CAUSE_REPORT.md` §12.5a). bge is reported only as a
  retrieval-only ablation. The paper discusses this decision as a threat to internal validity (Section VII).
* **Provenance checks (§4).** Model digests, corpus content hashes, and prompt hashes must match
  `lock.json`, or the run stops.
* **Primary metric (§6).** Rubric score 1–5 from each of the three judges; RAG − vanilla per question with
  bootstrap confidence intervals over questions; pre-specified self-preference statistic
  bias(G) = s(G, G) − mean over judges J of s(J, G).
* **Secondary metrics (§8).** RAGAS faithfulness, answer relevancy, and context precision; ROUGE-L;
  retrieval metrics against the frozen gold files (§7).
* **Amendments.**
  1. (2026-10-27) urllib3 corpus pinned to 2.8.0.
  2. (2026-10-27) Operational: project-by-project execution and pinned package versions.
  3. (2026-10-28) langchain-community 0.4.1 (import incompatibility); project order.
  4. (2026-10-28) Technical fix for missing context-precision values, which were filled for urllib3;
     post hoc leniency/interaction decomposition L(J), I(G), reported alongside the unchanged bias(G).
  5. (2026-10-30) A credential file excluded from the PayApp corpus (86 files instead of 87), before any
     PayApp result of the main run existed.
  6. (2026-12-02, post hoc) Vanilla condition rerun with a codebase prefix, and chunk counts.
  7. (2026-12-05, post hoc) Reanalyses without new runs: the main claim returns to the pre-specified
     refusal-excluded estimand; the 15 development questions are disclosed and excluded in a sensitivity
     analysis; model-specific self-effects against off-diagonal leniency; exact tests.

## Development data and logs

* `validation/combined_2026-10-26/` contains experiments run **during development, before the plan was
  frozen**: retrieval comparisons of MiniLM and bge, a judged sample of 15 questions (K2, K6, K12, K18, K20;
  U1, U4, U5, U8, U12; P1, P3, P11, P17, P20; 90 judgments), and vanilla-prompt ablations (`van_ablate`,
  `van_sysfix`). They document how the pipeline decisions were reached. The paper discloses these 15
  development questions and reports its main contrasts without them (Table IX). The PayApp contexts in
  `gen_payapp_bge.jsonl` are reduced to file-path headers, as in `outputs/`.
* `ROOT_CAUSE_REPORT.md` (Turkish) is the development log: the failure mechanisms that were found (loss of
  provenance, template hubs, refusal-inflated baselines, and others) and the fixes, including the
  end-to-end embedding comparison in §12.5a.
* `rapor.md` and `rapor.html` are an early single-model report from development and are not used in the
  paper.

## Commit history (rewritten on 2026-12-05)

On 2026-12-05 the history of `main` was rewritten to remove private PayApp source code that an earlier version
of `validation/combined_2026-10-26/gen_payapp_bge.jsonl` and a zip archive contained, and an earlier manuscript
file. In every commit, `gen_payapp_bge.jsonl` was replaced by its cleaned version (contexts reduced to file-path
headers), and the zip and the manuscript file were removed. All other file contents, commit messages, and author
dates are unchanged; only the commit identifiers changed. Documents written before the rewrite cite the old
identifiers:

| Old | New | Commit |
|---|---|---|
| 48d3c21 | 48d3c21 | Initial upload (unchanged) |
| f85b101 | f85b101 | (unchanged) |
| 373c181 | 5614ef1 | Analysis plan frozen (2026-10-27) |
| 1c75f6c | 1098e13 | Report §13: plan commit recorded |
| 8e4b66f | f4fcc05 | Amendment 1 |
| cc5f695 | 6c8b136 | Report §13.7: Amendment 1 commit recorded |
| 7e551ff | 30f60b1 | Amendment 2 |
| 9222037 | 591cd4c | Edits |
| ddcb555 | 81d0f18 | Bug fix |
| 508d9c8 | 17bf56b | Amendment 4 |
| 402b850 | da3199a | Amendment 5 |
| c11a6d9 | d2019ce | Notebook restored to Amendment 4 |
| fe1ed18 | 8efedaf | Manuscript edits |
| a9f17b7 | ad15886 | Manuscript edits |
| d62a0f9 | 79c1307 | Amendment 6, outputs, reanalysis scripts, README |

## Notes

* The main run used temperature 0.1 without a fixed seed; each answer was generated once.
* PayApp is a private application; it can be verified only through the content hash in `lock.json`.
* `.env` files and the vector stores are excluded by `.gitignore`. No credentials are stored in this
  repository.
