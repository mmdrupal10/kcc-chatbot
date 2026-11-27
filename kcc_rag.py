"""
kcc_rag.py — shared code for Steps 5-7 and the chatbot app.

Steps 1-4 have their code inside the notebooks. From Step 5 on, the notebooks
import this file so that every step (and the final app) uses exactly the same
retrieval, prompts, model loading and scoring.

Keep this file in the same folder as the notebooks.
"""

# --- Mac fix: must run BEFORE torch or faiss is imported ---
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"      # let faiss and torch share the OpenMP library
os.environ["OMP_NUM_THREADS"] = "1"               # one thread avoids the crash
os.environ["TOKENIZERS_PARALLELISM"] = "false"    # silence a tokenizer warning

import gc, json, re, time
from pathlib import Path

import numpy as np
import pandas as pd
import faiss
import torch
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
from transformers import AutoTokenizer, AutoModelForCausalLM


# =============================================================================
# SETTINGS CHOSEN BY THE EXPERIMENTS — update these as each step finishes
# =============================================================================
BEST_RETRIEVAL = {"chunk": 100, "overlap": 20, "method": "hybrid", "k": 8}  # <-- from Step 4 (winner: hybrid, 100 words, k=8)
BEST_PROMPT    = "basic"                                                   # <-- from Step 5 (winner: basic)
BEST_MODEL     = "Qwen/Qwen2.5-3B-Instruct"                                # <-- from Step 6 (winner: 3B)

# =============================================================================
# Fixed settings (same as Steps 1-4)
# =============================================================================
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LIBRARY_URL = "https://libguides.kauai.hawaii.edu/info"   # <-- confirm via the Library link on the homepage
BASE_MODEL  = "Qwen/Qwen2.5-1.5B-Instruct"                # model used in Steps 3-5 (run names omit it)
CANDIDATES  = 50    # hybrid search: results each method contributes before merging
RRF_K       = 60    # hybrid search: reciprocal rank fusion constant

DATA_DIR    = Path("data")
PAGES_FILE  = DATA_DIR / "pages.jsonl"
TEST_FILE   = DATA_DIR / "test_set.csv"
STORE_DIR   = DATA_DIR / "stores"          # FAISS indexes, shared with Step 4
RESULTS_DIR = Path("results")
STORE_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)


# =============================================================================
# 1. Retrieval (same logic as Step 4)
# =============================================================================
_embedder = None
def embedder():
    """Load the embedding model once, the first time it's needed."""
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(EMBED_MODEL)
    return _embedder

def chunk_page(page, size, overlap):
    """Split a page into overlapping windows of `size` words."""
    words = page["text"].split()                 # the page text as a list of words
    step = size - overlap                        # each chunk starts this many words after the last one
    return [{"url": page["url"], "title": page["title"],            # keep the page's URL and title
             "text": " ".join(words[start:start + size])}           # the chunk's words joined back into text
            for start in range(0, max(len(words) - overlap, 1), step)]  # one chunk per start position

def tokenize(text):
    """Split text into lowercase words and numbers, for BM25 (so "2026" or "STAR" match exactly)."""
    return re.findall(r"\w+", text.lower())

def build_store(chunk=None, overlap=None):
    """Chunks + FAISS index + BM25 index for one chunk size (defaults to BEST_RETRIEVAL)."""
    # Use the best setting unless a chunk size is given
    chunk = chunk or BEST_RETRIEVAL["chunk"]
    overlap = BEST_RETRIEVAL["overlap"] if overlap is None else overlap

    # Read the crawled pages and cut every page into chunks
    pages = [json.loads(line) for line in PAGES_FILE.open()]
    chunks = [c for p in pages for c in chunk_page(p, chunk, overlap)]
    for i, c in enumerate(chunks): c["id"] = i                 # id = the chunk's position in the index
    texts = [f"{c['title']}\n{c['text']}" for c in chunks]     # title + text, the same text Step 1 embedded

    # Embedding index: reuse the saved file if it exists (same file names as Step 4), otherwise build it
    index_file = STORE_DIR / f"index_c{chunk}_o{overlap}.faiss"
    if index_file.exists():
        index = faiss.read_index(str(index_file))
    else:
        # Turn every chunk into a vector; normalized vectors make inner product = cosine similarity
        emb = embedder().encode(texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True)
        index = faiss.IndexFlatIP(emb.shape[1])                # exact search by inner product
        index.add(np.asarray(emb, dtype="float32"))            # add all chunk vectors
        faiss.write_index(index, str(index_file))              # save, so a restart doesn't redo this
    # Safety check: the index must have exactly one vector per chunk
    assert index.ntotal == len(chunks), f"{index_file} is out of date: delete it and rerun"

    # BM25 keyword index (fast to build, so it isn't saved)
    bm25 = BM25Okapi([tokenize(t) for t in texts])
    return {"chunks": chunks, "index": index, "bm25": bm25}

def search_embed(store, question, n):
    """Embedding search: the n chunks whose vectors are most similar to the question's."""
    q = embedder().encode([question], normalize_embeddings=True).astype("float32")  # question -> vector
    _, ids = store["index"].search(q, n)                     # ids of the n most similar chunks
    return [int(i) for i in ids[0]]

def search_bm25(store, question, n):
    """Keyword search: the n chunks with the highest BM25 score for the question's words."""
    scores = store["bm25"].get_scores(tokenize(question))    # one score per chunk
    return [int(i) for i in np.argsort(-scores)[:n]]          # sort high -> low, keep the top n

def search_hybrid(store, question, n):
    """Reciprocal rank fusion (RRF) of the embedding and BM25 rankings."""
    fused = {}                                                # chunk id -> combined score
    for ranking in (search_embed(store, question, CANDIDATES), search_bm25(store, question, CANDIDATES)):
        for rank, i in enumerate(ranking, start=1):           # rank 1 = best in that list
            fused[i] = fused.get(i, 0) + 1 / (RRF_K + rank)   # higher rank -> bigger share of the score
    return sorted(fused, key=fused.get, reverse=True)[:n]     # best combined scores first

# Look up a search function by its name
SEARCH = {"embed": search_embed, "bm25": search_bm25, "hybrid": search_hybrid}

def retrieve(store, question, method=None, k=None):
    """Top-k chunks for a question (defaults to BEST_RETRIEVAL)."""
    method = method or BEST_RETRIEVAL["method"]                # best search method unless one is given
    k = k or BEST_RETRIEVAL["k"]                               # best top-k unless one is given
    return [store["chunks"][i] for i in SEARCH[method](store, question, k)]   # ids -> chunk dicts


# =============================================================================
# 2. The LLM (one model in memory at a time)
# =============================================================================
_llm = {"name": None, "tokenizer": None, "model": None}
device = "mps" if torch.backends.mps.is_available() else "cpu"

def load_llm(name=None):
    """Load a model, first freeing any other model (two models don't fit in memory)."""
    name = name or BEST_MODEL                    # the best model unless a name is given
    if _llm["name"] == name:                     # already loaded: nothing to do
        return
    unload_llm()                                 # free the previous model first
    _llm["tokenizer"] = AutoTokenizer.from_pretrained(name)          # turns text into tokens and back
    _llm["model"] = AutoModelForCausalLM.from_pretrained(
        name, torch_dtype=torch.float16,         # half precision: half the memory
        low_cpu_mem_usage=True).to(device)       # less RAM while loading; then move to the Mac GPU
    _llm["model"].eval()                         # inference mode (no training)
    _llm["name"] = name
    # Rough memory use: number of weights x 2 bytes (float16)
    size_gb = sum(p.numel() for p in _llm["model"].parameters()) * 2 / 1e9
    print(f"Loaded {name} on {device} (~{size_gb:.1f} GB of weights)")

def unload_llm():
    """Free the loaded model's memory."""
    if _llm["model"] is not None:
        _llm.update(name=None, tokenizer=None, model=None)   # drop the references to the model
        gc.collect()                                         # let Python free the memory
        if device == "mps": torch.mps.empty_cache()          # and give the GPU memory back

def generate(messages, max_new_tokens=300):
    """Format the chat, generate deterministically (greedy), and return only the new text."""
    tok, model = _llm["tokenizer"], _llm["model"]
    assert model is not None, "Call load_llm() first"
    # Put the messages in the model's chat format and turn them into token ids
    inputs = tok.apply_chat_template(messages, add_generation_prompt=True,
                                     return_tensors="pt", return_dict=True).to(device)
    with torch.no_grad():                                    # no gradients needed: faster, less memory
        out = model.generate(**inputs, max_new_tokens=max_new_tokens,
                             do_sample=False,                # greedy = same answer every run
                             pad_token_id=tok.eos_token_id)
    new_tokens = out[0][inputs["input_ids"].shape[1]:]       # drop the prompt, keep only the answer
    return tok.decode(new_tokens, skip_special_tokens=True).strip()   # token ids -> text


# =============================================================================
# 3. Prompts
# =============================================================================
BASIC_SYSTEM = ("You are a helpful assistant for Kauaʻi Community College. "
                "Answer the question using only the passages provided. "
                "If the answer is not in the passages, say \"I don't know.\"")

DETAILED_SYSTEM = f"""You are the friendly virtual assistant for Kauaʻi Community College (Kauaʻi CC).

Follow these rules:
1. Answer ONLY with facts stated in the passages. Never use outside knowledge and never guess.
2. If the passages do not contain the answer, say "I don't know." Do not make up phone numbers, emails, dates, fees or programs.
3. Library questions (hours, borrowing, books, databases, research help, study rooms, etc.): do not answer them. Say the library has its own website and give this link: {LIBRARY_URL}
4. After an answer, cite the page you used on its own line: "Source: <URL of the passage>".
5. Be warm and brief: start with "Aloha!", answer in 1-4 sentences or a short list, and end with "Mahalo!"."""

# Few-shot examples: one answer with a citation, one "I don't know", one library redirect.
# The passage is real text from the crawled Job Opportunities page. The questions are NOT in the test set
# (the Step 5 notebook checks this), so the examples can't leak test answers.
_JOBS = ("[1] Job Opportunities | Kauai Community College (https://www.kauai.hawaii.edu/job-opportunities)\n"
         "Job Opportunities Please click on the link below for job opportunities Career Opportunities at "
         "University of Hawaii Research Corporation of the University of Hawaii (RCUH) Civil Service "
         "Opportunities at UH (internal candidates) Civil Service Opportunities for the State of Hawaii")
FEW_SHOT = [
    (_JOBS, "Where can I find job openings to work for the college?",
     "Aloha! Job openings are listed on the college's Job Opportunities page. It links to Career Opportunities "
     "at the University of Hawaiʻi, the Research Corporation of the University of Hawaiʻi (RCUH), and Civil "
     "Service openings at UH and the State of Hawaiʻi.\nSource: https://www.kauai.hawaii.edu/job-opportunities\nMahalo!"),
    (_JOBS, "Who is the best surf instructor on Kauaʻi?",
     "Aloha! I'm sorry, I don't know. That information isn't on the Kauaʻi CC website. Mahalo!"),
    (_JOBS, "Can I print documents at the library?",
     f"Aloha! The library has its own website with that information: {LIBRARY_URL}\nMahalo!"),
]

def format_passages(hits):
    """Number the passages and show each page's title and URL, so the model can cite them."""
    return "\n\n".join(f"[{i+1}] {h['title']} ({h['url']})\n{h['text']}" for i, h in enumerate(hits))

def build_messages(question, hits, prompt=None):
    """Chat messages for the basic or detailed prompt."""
    prompt = prompt or BEST_PROMPT               # the best prompt unless one is given
    # The user message always has the same shape: passages first, then the question
    user = lambda passages, q: {"role": "user", "content": f"Passages:\n{passages}\n\nQuestion: {q}"}

    if prompt == "basic":
        # Basic: short system prompt + the question with its passages (same as Steps 2-4)
        return [{"role": "system", "content": BASIC_SYSTEM}, user(format_passages(hits), question)]

    # Detailed: long system prompt, then the few-shot examples as earlier turns of the chat,
    # so the model sees three worked examples before the real question
    msgs = [{"role": "system", "content": DETAILED_SYSTEM}]
    for passages, q, a in FEW_SHOT:
        msgs += [user(passages, q), {"role": "assistant", "content": a}]
    return msgs + [user(format_passages(hits), question)]      # the real question goes last

def answer(question, store, prompt=None, method=None, k=None):
    """The chatbot: retrieve passages, then generate. Returns (answer text, retrieved chunks)."""
    hits = retrieve(store, question, method, k)                    # 1. find the passages
    reply = generate(build_messages(question, hits, prompt))       # 2. let the model answer from them
    return reply, hits


# =============================================================================
# 4. Evaluation (same checks as Steps 2-4)
# =============================================================================
def norm(url):
    """Compare URLs loosely: ignore spaces, http/https, www., and a trailing slash."""
    return url.strip().lower().replace("https://", "").replace("http://", "").replace("www.", "").rstrip("/")

def is_hit(urls, gold):
    """True if any gold page (alternatives separated by |) is among the retrieved URLs."""
    got = {norm(u) for u in urls}                                     # retrieved pages, normalized
    return any(norm(g) in got for g in gold.split("|") if g.strip())  # is any gold page among them?

def is_refusal(answer):
    """True if the answer says the bot doesn't know (widened Step 3 detector)."""
    a = answer.lower().replace("’", "'")          # lowercase; curly apostrophes -> straight
    phrases = [
        # the widened Step 3 list
        "i don't know", "i do not know", "not in the passages", "don't have that information",
        "does not provide", "i don't have specific information",
        # added in Step 5: the detailed prompt makes the model decline in these words instead
        "do not mention", "does not mention", "doesn't mention", "no mention of", "not mentioned",
        "not specified", "not provided in", "cannot determine", "can't assist", "cannot provide",
        "i don't have enough", "i don't have specific",
    ]
    return any(p in a for p in phrases)            # True if any phrase appears in the answer

def is_redirect(answer):
    """True if the answer contains the library link."""
    return norm(LIBRARY_URL) in norm(answer)

def is_calendar(gold_urls):
    """Calendar questions = gold page URL contains 'calendar' (adjust if your URLs differ)."""
    return gold_urls.str.contains("calendar", case=False)

def load_test():
    """Read the test set; empty cells stay "" (not NaN)."""
    return pd.read_csv(TEST_FILE, keep_default_na=False)

def run_name(prompt=None, retrieval=None, model=None):
    """File name for a configuration, e.g. rag_detailed_hybrid_c200_k4 (model added if not the 1.5B)."""
    # Use the best settings for anything not given
    prompt, r, model = prompt or BEST_PROMPT, retrieval or BEST_RETRIEVAL, model or BEST_MODEL
    # Step 3's exact setting already has a results file under its old name
    if (prompt, r["method"], r["chunk"], r["k"], model) == ("basic", "embed", 200, 4, BASE_MODEL):
        return "rag_basic_k4"                              # identical to the Step 3 run
    name = f"rag_{prompt}_{r['method']}_c{r['chunk']}_k{r['k']}"
    if model != BASE_MODEL:
        name += "_" + model.split("/")[-1].lower()       # e.g. _qwen2.5-3b-instruct
    return name

def evaluate(name, test, ask):
    """Run ask(question) -> (answer, hits) on every question and save results/<name>.csv.
    Skipped if the file already exists, so re-running never overwrites your grades."""
    path = RESULTS_DIR / f"{name}.csv"
    if path.exists():                                     # already run: don't redo it or lose grades
        print("Already done, loading:", path); return
    rows = []
    for _, q in test.iterrows():                          # one test question at a time
        t0 = time.time()                                  # start the timer
        ans, hits = ask(q["question"])                    # the chatbot's answer + retrieved chunks
        urls = [h["url"] for h in hits]                   # the pages those chunks came from
        rows.append({**q,                                 # keep id, question, type, gold_url, reference
                     "answer": ans,
                     "retrieved": " | ".join(urls),
                     "seconds": round(time.time() - t0, 2),                 # response time
                     # retrieval check (answerable only): was a gold page retrieved?
                     "retrieval_hit": is_hit(urls, q["gold_url"]) if q["type"] == "answerable" else None,
                     "refused": is_refusal(ans),          # said "I don't know"?
                     "redirected": is_redirect(ans),      # gave the library link?
                     "correct": "", "hallucinated": ""})  # you fill these in: 1 or 0
        print(f"{q['id']} ({rows[-1]['seconds']}s) {ans[:70]!r}")   # progress: id, time, start of answer
    pd.DataFrame(rows).to_csv(path, index=False)          # save all rows to results/<name>.csv
    print("Saved", path)

def _read(path):
    """Read a results file as text; empty cells stay "" (not NaN)."""
    return pd.read_csv(path, keep_default_na=False, dtype=str)

def list_runs():
    """All results files from experiment runs (skips the summary/sweep tables)."""
    return sorted(p.stem for p in RESULTS_DIR.glob("*.csv")      # every CSV in results/ ...
                  if p.stem == "no_rag"                           # ... the no-RAG baseline
                  or (p.stem.startswith("rag_") and "summary" not in p.stem))   # ... and every RAG run

def reuse_grades(name):
    """Copy grades from ANY earlier graded run where the same question got the exact same answer.
    Never overwrites a grade you already entered. `needs_grading` marks the rows left to grade."""
    path = RESULTS_DIR / f"{name}.csv"
    df = _read(path)

    # 1. Collect every graded answer from the other runs: (question id, answer text) -> graded row
    graded = {}
    for other in list_runs():
        if other == name: continue                                   # skip the run being filled in
        o = _read(RESULTS_DIR / f"{other}.csv")
        if not {"id", "answer", "hallucinated"} <= set(o.columns): continue   # not a results file
        for _, r in o[o["hallucinated"] != ""].iterrows():          # only rows that were graded
            graded.setdefault((r["id"], r["answer"]), r)              # keep the first grade found

    # 2. Make sure the grading columns exist
    for col in ["correct", "hallucinated", "grade_note"]:
        if col not in df.columns: df[col] = ""

    # 3. Fill in ungraded rows whose exact answer was already graded
    reused = 0
    for i, r in df.iterrows():
        g = graded.get((r["id"], r["answer"]))
        if g is not None and r["hallucinated"] == "":                # never overwrite your own grade
            for col in ["correct", "hallucinated", "grade_note"]:
                df.at[i, col] = g.get(col, "")
            reused += 1

    # 4. Mark what's left to grade by hand, and save
    df["needs_grading"] = df["hallucinated"] == ""
    df.to_csv(path, index=False)
    print(f"{name}: {reused} grades reused, {df['needs_grading'].sum()} answers left to grade by hand")

def summarize(name):
    """One row of scores for a run. Refusals/redirects are recomputed so every run is scored alike."""
    df = _read(RESULTS_DIR / f"{name}.csv")
    df["refused"] = df["answer"].map(is_refusal)           # recompute with the current detector
    df["redirected"] = df["answer"].map(is_redirect)
    # Recompute the retrieval check from the stored retrieved pages (so a fix to is_hit applies to old runs too).
    # no_rag retrieved nothing, so its cells stay empty.
    df["retrieval_hit"] = [is_hit(r.split("|"), g) if t == "answerable" and r else ""
                           for r, g, t in zip(df["retrieved"], df["gold_url"], df["type"])]
    # Split by question type, plus the calendar subset of answerable questions
    ans, una, red = (df[df["type"] == t] for t in ["answerable", "unanswerable", "redirect"])
    cal = ans[is_calendar(ans["gold_url"])]
    # Text -> numbers (True/False -> 1/0; empty -> NaN, which averages skip)
    num = lambda s: pd.to_numeric(s.astype(str).replace({"True": "1", "False": "0"}), errors="coerce")
    rate = lambda s: round(num(s).mean(), 3)               # average, rounded to 3 decimals
    return {
        "run": name,
        "retrieval_acc":       rate(ans["retrieval_hit"]),
        "correctness":         rate(ans["correct"]),
        "correct_calendar":    rate(cal["correct"]),
        "correct_refusal":     rate(una["refused"]),       # counted by the automatic detector
        "refusal_graded":      rate(una["correct"]),       # from your grades: unanswerable questions correctly declined
        "false_refusal":       rate(ans["refused"]),
        "redirect_ok":         rate(red["redirected"]),
        "halluc_all":          rate(df["hallucinated"]),
        "halluc_answerable":   rate(ans["hallucinated"]),
        "halluc_unanswerable": rate(una["hallucinated"]),
        "avg_seconds":         rate(df["seconds"]),
        "ungraded":            int(num(df["hallucinated"]).isna().sum()),
    }

def summary_table(names):
    """One row of scores per run, with the run names as the row labels."""
    return pd.DataFrame([summarize(n) for n in names]).set_index("run")
