# Kauaʻi CC Chatbot

A chatbot for Kauaʻi Community College that answers **only from the college website** (kauai.hawaii.edu) and says **“I don’t know”** when the website doesn’t have the answer. It uses retrieval-augmented generation (RAG) with a small open model that runs locally on a laptop.

ICS 691C final project · Maritza Medina · Fall 2026

![From no RAG to the final chatbot](figures/chart1_journey.png)

## Why

Every semester, students, families and community members ask the college the same questions: how to apply, when the financial aid deadline is, what the nursing program needs. The answers are on the website but can be hard to find. Most chatbots make up an answer when they don’t know, and a wrong deadline can cost a student real time and money. The goal of this project is a chatbot that answers only from the website, cites the page it used, and admits when it doesn’t know.

## How it works

1. **Crawl** the site: 263 distinct pages, duplicate addresses removed.
2. **Chunk** each page into 100-word passages (20-word overlap) that keep their page link: 2,579 passages.
3. **Search** with hybrid retrieval: embeddings (`all-MiniLM-L6-v2` + FAISS) for meaning and BM25 for keywords, merged with reciprocal rank fusion; the top 8 passages are kept.
4. **Answer** with `Qwen/Qwen2.5-3B-Instruct` (greedy decoding), told to use only the passages and to say “I don’t know” otherwise.
5. **Cite**: the app shows a Source link to the best-matching page under each answer.

Everything runs locally on a Mac with Apple Silicon (PyTorch `mps`): no cloud service and no student data.

## Scope: proposal vs. final project

The proposal planned RAG followed by fine-tuning (SFT vs. DPO with LoRA). After the professor’s feedback, the scope became **RAG + prompt engineering only**. The proposal’s “extra tests if time allows” (chunk size, top-k, model size) became the main experiments. The production site was used instead of the beta site because it has the up-to-date information. Fine-tuning is listed under future work.

## Results

All versions answered the same fixed test set of **203 questions**: 143 answerable, 40 unanswerable (should say “I don’t know”) and 20 library questions (the library has its own website).

| Version | Right page found | Correct (answerable) | Calendar correct | Declines unanswerable | Hallucination (all) | Seconds / answer |
|---|---|---|---|---|---|---|
| Model alone, no RAG (Qwen2.5-1.5B) | — | 0.175 | 0.056 | 0.400 | 0.424 | 6.2 |
| Basic RAG: embeddings, 200-word chunks, k=4 | 0.713 | 0.699 | 0.111 | 0.850 | 0.128 | 4.4 |
| Hybrid search, 100-word chunks, k=8 | 0.909 | 0.734 | 0.167 | 0.800 | 0.158 | 4.6 |
| + detailed prompt (rejected) | 0.909 | 0.755 | 0.167 | 0.450 | 0.281 | 11.0 |
| **+ Qwen2.5-3B (final)** | **0.909** | **0.804** | **0.222** | **0.925** | **0.099** | **11.7** |
| Final settings on the clean full-site crawl (app) | 0.930 | | | | | |

Refusal precision (when it says “I don’t know”, how often that is right): basic RAG 0.69, hybrid 1.5B 0.97, detailed prompt 0.86, final 3B 0.80.

**Lessons**
- **Search matters most.** Hybrid search with smaller chunks raised the right-page rate from 71% to 91% (93% on the full-site crawl). Among 36 settings (3 chunk sizes × 4 values of k × 3 search methods), hybrid search won at every chunk size and k.
- **A longer prompt backfired on a small model.** Strict rules plus few-shot examples nearly doubled hallucination (16% → 28%), cut correct refusals from 80% to 45%, and made answers 2.4× slower. The basic prompt was kept.
- **The bigger model was more accurate and more honest.** Qwen2.5-3B raised correctness to 80% and declined 93% of unanswerable questions, at about 2.5× the response time.

![Retrieval accuracy](figures/chart2_retrieval.png)

## Error analysis

![Remaining errors of the final chatbot](figures/chart3_errors.png)

- The final chatbot answers **89% of non-calendar questions** correctly.
- **Calendar questions** are 13% of the answerable questions but cause half of the errors: 14 of 18 are wrong. The calendar pages list a day number under a month heading (“1 – Last day to add…”), and the model links the day to the wrong month. For example, four different refund and withdrawal deadlines were all answered “November 20.”
- **23 of the 28 errors happen after the right page was found** (reading errors). The other 5 are search misses, mostly facts that appear only on one short page (the 88-word Financial Aid contact page).

## Repository layout

| Path | What it is |
|---|---|
| `kcc_step1_crawl_rag.ipynb` | Step 1: crawl the site, chunk, embed, first RAG answers |
| `kcc_step2_test_set_eval.ipynb` | Step 2: test set + evaluation code; runs the no-RAG and basic-RAG baselines |
| `kcc_step3_baseline.ipynb` | Step 3: baseline results and error analysis (reads graded files only) |
| `kcc_step4_retrieval.ipynb` | Step 4: chunk size × top-k × search method sweep, then generation for the best settings |
| `kcc_step5_prompt.ipynb` | Step 5: basic vs. detailed prompt |
| `kcc_step6_model_size.ipynb` | Step 6: Qwen2.5-1.5B vs. 3B |
| `kcc_step7_final.ipynb` | Step 7: final results table, error analysis, demo |
| `kcc_step8_full_site_app.ipynb` | Step 8: clean full-site crawl for the app, retrieval check, demo |
| `kcc_rag.py` | Shared code for Steps 5–8 and the app: retrieval, prompts, model loading, scoring. The final settings are at the top (`BEST_RETRIEVAL`, `BEST_PROMPT`, `BEST_MODEL`) |
| `kcc_chatbot_app.py` | The chat page (Gradio) |
| `data/test_set.csv` | The 203 test questions with gold pages and reference answers |
| `data/pages.jsonl` | The crawl used for the experiments (Steps 1–7) |
| `data_full/pages.jsonl` | The clean full-site crawl used by the app (Step 8) |
| `results/` | One CSV per run (answers, retrieved pages, timing, grades) and the summary tables |
| `figures/` | The three charts and the script that draws them |
| `presentation/` | The final presentation slides (PDF) |

## Setup

Tested on a MacBook with Apple Silicon, Python 3.13, Anaconda.

```bash
conda create -n kcc python=3.13 -y
conda activate kcc
conda install -y -c pytorch faiss-cpu        # faiss from conda avoids a macOS crash
pip install -r requirements.txt
```

The models download from Hugging Face on first use (Qwen2.5-3B is about 6 GB; it needs about 7 GB of free memory).

## How to run

**The chat app** (after Step 8 has built `data_full/`, or using `data/`):

```bash
python kcc_chatbot_app.py
```

A browser tab opens at http://127.0.0.1:7860.

**The notebooks** run in order with Kernel → Restart & Run All, one at a time (two loaded models do not fit in memory). Notes:
- Step 1 loads `data/pages.jsonl` if it exists; delete it to crawl again. A new crawl changes the pages, so the graded results would no longer match.
- Step 2’s evaluation cell regenerates `results/no_rag.csv` and `results/rag_basic_k4.csv` and **overwrites their grades**. Skip it to keep the graded files. From Step 4 on, a run whose results file exists is loaded instead of re-run.
- After each step, update the matching `BEST_…` setting at the top of `kcc_rag.py`.
- Start Jupyter with `caffeinate -i jupyter notebook` so the Mac doesn’t sleep during long runs. Each full run of the 203 questions takes about 15 minutes with the 1.5B model and about 40 minutes with the 3B model.

## Evaluation notes

- **Grading.** `correct` = the answer matches the reference (an answer supported by any page on the site counts). `hallucinated` = the answer states a false or invented fact. A “no” that is true in the real world but not stated on the site is graded 0/0. Borderline calls are explained in the `grade_note` column.
- **AI-assisted grading.** The baseline runs were graded by hand. For later runs, an AI assistant drafted grades against the reference answers and the crawled page text (notes start with “AI:”); every draft was reviewed by hand, with flagged rows checked first.
- **Retrieval check.** A hit means a gold page is among the top-k retrieved chunks. A formatting issue (spaces around `|` in six gold-URL cells) was found late and fixed in the code. All retrieval numbers above are the corrected values, recomputed from the stored retrieved pages without re-running any model.
- Library questions were scored as a separate category, since the library has its own website (`libguides.kauai.hawaii.edu`).

## Limitations and future work

- **Calendar dates** are still often misread. Rewriting calendar lines with their full date during crawling (“September 1, 2026 – Last day to add…”) should help.
- **PDFs** (catalog, program sheets) are not included; the crawler indexes web pages only.
- **Library questions** get “I don’t know” rather than a link to the library website; a one-line redirect rule could fix this for the 3B model.
- About **12 seconds per answer**, and **no conversation memory**: each question is answered on its own.
- **Fine-tuning** (SFT, DPO) from the original proposal is the natural next step: most remaining errors are reading errors, which is what it targets.

## Acknowledgments

ICS 691C, University of Hawaiʻi. Thanks to Prof. Sadowski for feedback on the project scope. Website content © Kauaʻi Community College; only public pages were used.
