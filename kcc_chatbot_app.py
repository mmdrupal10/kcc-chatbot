"""
kcc_chatbot_app.py — the Kauaʻi CC chatbot as a local web page (Gradio).

It uses the final settings in kcc_rag.py (BEST_RETRIEVAL, BEST_PROMPT, BEST_MODEL).

Run from Terminal, in the project folder:
    conda activate kcc
    python kcc_chatbot_app.py
A browser tab opens at http://127.0.0.1:7860. Press Ctrl+C in Terminal to stop.

Or launch it from the Step 7 notebook (last section).
"""
import time               # to time each answer
import gradio as gr        # builds the chat web page
import kcc_rag as k        # the chatbot itself (retrieval, prompt, model)

# Example questions shown as buttons under the chat box
EXAMPLES = [
    "How do I apply to Kauaʻi CC?",
    "When is the last day to drop a class this semester?",
    "Is there a food pantry for students?",
    "What are the library hours?",
]

def build_demo(store):
    """Build the chat page. `store` is the chunk store from k.build_store()."""

    def respond(message, history):
        # Each question is answered on its own: the bot retrieves passages for the latest message only.
        t0 = time.time()
        reply, hits = k.answer(message, store)
        seconds = time.time() - t0

        # Under a real answer, add the page links. The hits are in rank order (best match first),
        # so the first page is the most likely source of the answer.
        if not k.is_refusal(reply) and not k.is_redirect(reply):
            pages = {}                                              # url -> page title, best first, no duplicates
            for h in hits:
                pages.setdefault(h["url"], h["title"].split("|")[0].strip())   # keep the title before " | Kauai..."
            ranked = list(pages.items())
            source_url, source_title = ranked[0]                    # the top-ranked page
            reply += f"\n\n**Source:** [{source_title}]({source_url})"
            more = ranked[1:3]                                      # up to 2 other related pages
            if more:
                reply += "\n\n<sub>Related: " + " · ".join(f"[{t}]({u})" for u, t in more) + "</sub>"
        return reply + f"\n\n<sub>Answered in {seconds:.1f} s</sub>"

    # A ready-made chat page: a message box, the conversation, and example buttons
    return gr.ChatInterface(
        fn=respond,                                   # called with every new message
        title="Kauaʻi Community College Chatbot",     # heading at the top of the page
        description=(                                 # short text under the heading
"Aloha! Ask about admissions, tuition, financial aid, programs, dates and student services. "
                     "Answers come only from the Kauaʻi CC website (kauai.hawaii.edu). "
                     "If the website doesn't say, the bot will tell you it doesn't know."),
        examples=EXAMPLES,                            # clickable example questions
    )

# This part runs only when you start the file from Terminal (python kcc_chatbot_app.py)
if __name__ == "__main__":
    # Use the full-site crawl from Step 8 if it exists; otherwise the experiment crawl in data/
    from pathlib import Path
    if Path("data_full/pages.jsonl").exists():
        k.PAGES_FILE = Path("data_full/pages.jsonl")
        k.STORE_DIR = Path("data_full/stores")
        print("Using the full-site crawl (data_full/)")
    store = k.build_store()                   # chunks + indexes for the final retrieval setting
    k.load_llm()                              # the final model
    build_demo(store).launch(inbrowser=True)  # start the page and open it in the browser
