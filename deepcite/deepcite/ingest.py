"""Load local .md/.txt files into overlapping paragraph-packed chunks (idea from rag-eval-rerank)."""
import os, re, collections

def paragraphs(text):
    return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]

def load_folder(folder, exts=(".md", ".txt")):
    docs = []
    for root, _, files in os.walk(folder):
        for f in sorted(files):
            if f.lower().endswith(exts):
                path = os.path.join(root, f)
                with open(path, encoding="utf-8", errors="ignore") as fh:
                    docs.append({"title": f, "url": "file://" + os.path.abspath(path), "content": fh.read()})
    return docs

def chunk_docs(docs, max_words=110, overlap=1, min_len=40):
    """Drop paragraphs repeated in 3+ docs (boilerplate) and tiny fragments, then pack paragraphs up to max_words."""
    freq = collections.Counter(p for d in docs for p in set(paragraphs(d["content"])))
    chunks = []
    for d in docs:
        paras = [p for p in paragraphs(d["content"]) if (len(docs) < 3 or freq[p] < 3) and len(p) >= min_len]
        cur, n = [], 0
        def flush():
            if cur: chunks.append({"doc": d["title"], "url": d["url"], "text": "\n\n".join(cur)})
        for p in paras:
            w = len(p.split())
            if cur and n + w > max_words:
                flush(); cur = cur[-overlap:] if overlap else []; n = sum(len(x.split()) for x in cur)
            cur.append(p); n += w
        flush()
    for i, c in enumerate(chunks): c["id"] = i
    return chunks
