"""python -m deepcite.cli "question" [--notes FOLDER] [--dense] [--no-web] [--no-read] [--out report.md]
Set LLM_PROVIDER (groq / openai / gemini / ollama / pollinations); see deepcite/llm.py."""
import argparse, sys
from deepcite.graph import build_graph
from deepcite.llm import chat
from deepcite.fetch import web_search, fetch_text
from deepcite.ingest import load_folder, chunk_docs
from deepcite.retrieve import LocalIndex

def main(argv=None):
    ap = argparse.ArgumentParser(prog="deepcite", description="Cited research over your notes and the web.")
    ap.add_argument("goal", nargs="+")
    ap.add_argument("--notes", help="folder of .md/.txt files to search first")
    ap.add_argument("--dense", action="store_true", help="add embedding search for notes (pip install fastembed)")
    ap.add_argument("--no-web", action="store_true"); ap.add_argument("--no-read", action="store_true", help="snippets only, do not open pages")
    ap.add_argument("--out", help="write the report to this markdown file")
    a = ap.parse_args(argv)
    local = None
    if a.notes:
        chunks = chunk_docs(load_folder(a.notes))
        if not chunks: sys.exit(f"No .md/.txt text found in {a.notes}")
        local = LocalIndex(chunks, dense=a.dense)
    search = (lambda q: []) if a.no_web else web_search
    if a.no_web and local is None: sys.exit("Nothing to search: give --notes or drop --no-web")
    app = build_graph(lambda m: chat(m, max_tokens=1500), search, local=local, read=None if (a.no_read or a.no_web) else fetch_text)
    out = app.invoke({"goal": " ".join(a.goal), "findings": [], "log": [], "scores": []})
    print("\n".join(out["log"])); print("\n" + out["report"])
    if a.out: open(a.out, "w", encoding="utf-8").write(out["report"] + "\n")

if __name__ == "__main__":
    main()
