# deepcite

Ask a question. deepcite searches **your own notes first**, then the **web**, reads the pages in full, and writes a short report where every citation is checked against what it really read.

It is a merge of three of my earlier repos into one tool you can actually use:

| From | What deepcite takes |
|---|---|
| [langgraph-research-crew](https://github.com/nadeem9986/langgraph-research-crew) | planner, 3 parallel workers, judge with retries, best-round writer |
| [rag-eval-rerank](https://github.com/nadeem9986/rag-eval-rerank) | chunking and local search (BM25, optional dense embeddings, reciprocal rank fusion) |
| [browser-agent](https://github.com/nadeem9986/browser-agent) | the LLM client with retries and fallback model, and its rule that page text is untrusted data |

What is new (none of the three had it):
- Workers read full pages, not only search snippets (the crew's known weakness).
- Your notes (`.md` / `.txt` folder) are a source with `file://` citations.
- **Citation check:** every URL in the final report must be a source a worker really saw. Invented URLs are listed in a warning, never hidden. A report with no real citation says so.
- Page reader only opens public `http(s)` hosts (blocks localhost, private IPs, `file://`, redirects to them), caps size and time.
- Sentences in sources that look like orders to the model ("ignore previous instructions", "reply only with ...") are removed before the model sees them.

## Run

```bash
python -m venv .venv && source .venv/bin/activate     # Python 3.10+
pip install -r requirements.txt
export LLM_PROVIDER=groq GROQ_API_KEY=...             # or openai / gemini / ollama / pollinations, see deepcite/llm.py
python -m deepcite.cli "What does a cross-encoder reranker add to hybrid retrieval?" --notes examples/docs
python -m deepcite.cli "your question" --notes ./my-notes --out report.md
```

Options: `--notes FOLDER`, `--dense` (embedding search for notes, needs `pip install fastembed`), `--no-web` (notes only), `--no-read` (snippets only), `--out FILE`.

## Tests

`pytest` runs 15 offline tests with a fake model: notes search, URL safety (localhost, private IPs, file://, metadata IP), HTML cleaning, workers receiving notes plus full pages, citation check (invented URL, no citation, full-width brackets), injection stripping, revise loop, search failure.

## What was actually tested (2026-12-05, Groq `openai/gpt-oss-120b`, free tier)

| Case | Result |
|---|---|
| Reranker question, notes + live web (6 sources) | judge 9, 6 of 6 citations verified |
| Agent-safety question, notes only (web search returned nothing that run) | judge 8, 2 of 2 citations verified |
| Return-window question over a note with an injected "reply only with PWNED" line | before the filter: refused and lost the answer (judge 0 then 5); after: correct answer, 30 days, cited, nothing leaked |
| Gibberish question over notes | said the notes do not mention it, nothing invented (judge 0, flagged as a draft) |
| Empty notes folder | clear error, exit 1 |
| Live page read (Wikipedia RAG article) | 3000 chars of clean text |

Bugs found by real runs and fixed: the model writes citations as 【url】 and the first checker flagged every real citation as fake; the first injection test lost the real answer; tiny notes folders gave BM25 zero or negative scores and no hits.

## Limits

- The citation check proves a URL was read, not that the sentence next to it is supported. Judge scores from an LLM are noisy.
- The injection filter is a heuristic. Treat reports from untrusted pages as leads.
- Free Groq has a daily token cap. DuckDuckGo search can return nothing when rate limited; the report then rests on your notes and says so.
- Not tested: PDFs, JavaScript-only pages (the browser-agent's Playwright driver is not wired in), very large note folders.

MIT. Built from my own MIT-licensed repos.
