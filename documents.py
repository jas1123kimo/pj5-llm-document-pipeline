"""Read bounded local documents or explicitly requested public HTTPS HTML pages."""
import io
import ipaddress
import re
import socket
import unicodedata
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path

MAX_BYTES = 10 * 1024 * 1024
MAX_TEXT = 300_000
FORMATS = {".txt", ".md", ".html", ".htm", ".pdf", ".docx"}


@dataclass(frozen=True)
class Source:
    key: str
    kind: str
    raw: bytes


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def read_source(value, allow_web=False):
    if value.startswith(("http://", "https://")):
        if not allow_web:
            raise ValueError("Web fetching requires --allow-web")
        url = urllib.parse.urlsplit(value)
        if (url.scheme != "https" or not url.hostname or url.username or url.password
                or url.port not in (None, 443)):
            raise ValueError("Only public HTTPS URLs without credentials are supported")
        addresses = socket.getaddrinfo(url.hostname, 443, type=socket.SOCK_STREAM)
        if not addresses or any(not ipaddress.ip_address(a[4][0]).is_global for a in addresses):
            raise ValueError("Non-public network address")
        # Local trusted CLI only: this check is not a hardened SSRF/DNS-rebinding boundary.
        key = urllib.parse.urlunsplit(url._replace(fragment=""))
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
        request = urllib.request.Request(key, headers={"User-Agent": "PJ5-Document-Demo/1.0"})
        with opener.open(request, timeout=15) as response:
            if response.headers.get_content_type() != "text/html":
                raise ValueError("Remote input must be HTML")
            raw = response.read(MAX_BYTES + 1)
        kind = ".html"
    else:
        path = Path(value).resolve(strict=True)
        kind = path.suffix.lower()
        if not path.is_file() or kind not in FORMATS:
            raise ValueError("Unsupported local file")
        key = path.as_uri()
        with path.open("rb") as f:
            raw = f.read(MAX_BYTES + 1)
    if not raw or len(raw) > MAX_BYTES:
        raise ValueError("Input must contain 1 byte to 10 MiB")
    return Source(key, kind, raw)


class HTMLText(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.hidden = []
        self.parts = []

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style", "head", "noscript"}:
            self.hidden.append(tag)

    def handle_endtag(self, tag):
        if self.hidden and self.hidden[-1] == tag:
            self.hidden.pop()

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)


def clean(text):
    text = unicodedata.normalize("NFC", text)
    return " ".join(text.split())


def parse(source):
    """Return (section label, cleaned text) pairs; PDF labels retain page numbers."""
    raw, kind = source.raw, source.kind
    if kind == ".pdf":
        from pypdf import PdfReader
        pdf = PdfReader(io.BytesIO(raw))
        if len(pdf.pages) > 200:
            raise ValueError("PDF exceeds 200 pages")
        parts = [(f"page:{i}", p.extract_text() or "") for i, p in enumerate(pdf.pages, 1)]
    elif kind == ".docx":
        from docx import Document
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            if sum(e.file_size for e in z.infolist()) > 50 * 1024 * 1024:
                raise ValueError("DOCX expanded size exceeds 50 MiB")
        doc = Document(io.BytesIO(raw))
        parts = [("paragraphs", "\n".join(p.text for p in doc.paragraphs))]
        for i, table in enumerate(doc.tables, 1):
            parts.append((f"table:{i}", "\n".join(" | ".join(c.text for c in row.cells)
                                                  for row in table.rows)))
    elif kind in {".html", ".htm"}:
        parser = HTMLText()
        parser.feed(raw.decode("utf-8-sig"))
        parser.close()
        parts = [("html", " ".join(parser.parts))]
    elif kind in {".txt", ".md"}:
        parts = [("document", raw.decode("utf-8-sig"))]
    else:
        raise ValueError("Unsupported format")
    parts = [(label, clean(text)) for label, text in parts]
    parts = [(label, text) for label, text in parts if text]
    if not parts or sum(len(text) for _, text in parts) > MAX_TEXT:
        raise ValueError("Missing text or extracted text exceeds limit; OCR is not implemented")
    return parts


def chunk_sections(sections, size=850, overlap=120):
    if not 0 <= overlap < size:
        raise ValueError("Require 0 <= overlap < size")
    chunks = []
    for section, text in sections:
        start = 0
        while start < len(text):
            end = min(start + size, len(text))
            chunks.append({"section": section, "text": text[start:end]})
            if end == len(text):
                break
            start = end - overlap
    if len(chunks) > 500:
        raise ValueError("Too many chunks")
    return chunks
