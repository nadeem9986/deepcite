"""Read a full web page as text (the crew's old workers only saw search snippets).
Safety: http/https only, public hosts only (no localhost or private IPs), size and time capped, page text is data."""
import ipaddress, socket, urllib.parse
import requests
from bs4 import BeautifulSoup

MAX_BYTES = 1_500_000

def is_public_url(url):
    p = urllib.parse.urlparse(url)
    if p.scheme not in ("http", "https") or not p.hostname: return False
    try:
        infos = socket.getaddrinfo(p.hostname, None)
    except OSError:
        return False
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast: return False
    return True

def html_to_text(html, limit=3000):
    soup = BeautifulSoup(html, "html.parser")
    for t in soup(["script", "style", "nav", "footer", "header", "aside", "form", "noscript", "svg"]): t.decompose()
    text = "\n".join(l.strip() for l in soup.get_text("\n").splitlines() if len(l.strip()) > 40)
    return text[:limit]

def fetch_text(url, limit=3000, timeout=12):
    """Return page text or '' (never raises). Redirects are re-checked."""
    try:
        cur = url
        for _ in range(4):
            if not is_public_url(cur): return ""
            r = requests.get(cur, timeout=timeout, stream=True, allow_redirects=False,
                             headers={"User-Agent": "deepcite/0.1 (research tool)"})
            if r.is_redirect and r.headers.get("location"):
                cur = urllib.parse.urljoin(cur, r.headers["location"]); continue
            ctype = r.headers.get("content-type", "")
            if r.status_code != 200 or ("html" not in ctype and "text" not in ctype): return ""
            body = r.raw.read(MAX_BYTES, decode_content=True)
            return html_to_text(body.decode(r.encoding or "utf-8", errors="ignore"), limit)
    except Exception:
        return ""
    return ""

def web_search(query, n=4):
    try:
        from ddgs import DDGS
        return [{"title": r.get("title", ""), "url": r.get("href", ""), "snippet": r.get("body", "")}
                for r in DDGS().text(query, max_results=n)]
    except Exception as e:
        return []
