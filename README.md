# PJ5 — LLM Document Pipeline | 文件處理與增量索引

A Python document-ingestion and enrichment prototype for AI knowledge systems. It handles local PDF, DOCX, TXT, Markdown and HTML files, with opt-in public HTTPS HTML fetching. It extracts and cleans text, splits it into overlapping chunks, classifies and summarizes documents, generates vectors, and transactionally persists the results. A persistent local Qdrant mirror is optional.

## Architecture

```mermaid
flowchart TD
    A[Files or opt-in HTTPS HTML] --> B[Read source and SHA-256]
    B --> C{Same digest and profile?}
    C -->|Yes| K[Read existing SQLite snapshot]
    C -->|No| D[Parse and clean text]
    D --> E[Chunk with overlap]
    D --> F[Classify and summarize excerpt]
    E --> G[Generate embeddings in batches]
    F --> H[Validate metadata and vectors]
    G --> H
    H --> I[SQLite atomic document replacement]
    I --> K
    K --> Q{Qdrant enabled?}
    Q -->|Yes| R[Upsert current points and remove stale points]
    Q -->|No| S[Batch result and logs]
    R --> S
```

## Key features

- PDF page-aware extraction, DOCX paragraphs/tables, TXT, Markdown and HTML text extraction.
- Unicode normalization, whitespace cleaning, 850-character chunks and 120-character overlap.
- Offline default: keyword classification, excerpt summary, 128-dimensional lexical hash vectors. No API or model download.
- Optional OpenAI Structured Outputs for category, summary and keywords; text-embedding-3-small (1536 dimensions), batched in groups of 32.
- SHA-256 content fingerprints and separate processing profiles; unchanged content avoids repeated LLM and embedding calls.
- SQLite stores document metadata, chunks and vectors transactionally.
- Optional persistent local Qdrant mirror, stable point IDs and stale-point removal when a source is reprocessed.
- Per-document error handling, batch status output, bounded input and logging.
- Twelve unit tests, including optional PDF, DOCX and real local Qdrant tests.

## Quick start — free offline mode

Python 3.10+. Start from the repository root (also works in Codespaces). The bundled TXT and HTML examples need only Python's standard library:

```bash
python cli.py samples/timing.txt samples/memory.html
python cli.py samples/timing.txt samples/memory.html
python -m unittest -v test_pipeline
```

On the first run, each document should be marked `processed`; on the second, `skipped`. Use a new database with `--db another.sqlite3` for a clean demonstration. Edit a copy of a sample and run twice to see how changed content is reprocessed.

The JSON output reports status, source, digest, processing profile, chunk count, category, summary, keywords and whether Qdrant was synchronized.

## PDF, Word and Qdrant

```bash
python -m pip install -r requirements.txt
python cli.py samples/timing.txt samples/memory.html --qdrant-dir qdrant_data
# Replace these example filenames with your local files:
python cli.py manual.pdf report.docx --qdrant-dir qdrant_data
```

Without `--online`, these vectors remain lexical hash features, not learned semantic embeddings. Optional Qdrant collections are separated by processing profile, so offline and online vectors are not mixed.

## Online LLM metadata and semantic embeddings

Set OPENAI_API_KEY securely via environment variables or Codespaces secrets; do not commit credentials. Use only public or otherwise approved documents. The optional OPENAI_MODEL environment variable selects a compatible Responses API model (default: gpt-4.1-mini).

```bash
python cli.py samples/timing.txt samples/memory.html --online --qdrant-dir qdrant_data
```

This sends document excerpts and chunks to OpenAI and may incur charges. Summaries/classifications use only the first 12,000 cleaned characters; embeddings cover all accepted chunks. The pipeline checks metadata shape and vector dimensions, not factual accuracy.

## Optional live webpage ingestion

```bash
python cli.py --allow-web https://example.com/
```

This fetches only an explicitly provided HTTPS HTML URL with a public DNS result; redirects, credential-bearing URLs, proxies and nonstandard ports are disabled. This is a trusted local CLI, not a hardened server-side fetcher: DNS checks are not sufficient to prevent all SSRF or DNS-rebinding attacks. UTF-8 HTML is required; JavaScript rendering and recursive crawling are not supported. Comply with website access rules. Saved local HTML is preferable for repeatable demos.

## Data consistency and retries

SQLite is the canonical store. Updated documents replace metadata and chunks together in one transaction. If the optional Qdrant mirror fails after SQLite commits, the CLI reports failure; rerunning the source retries Qdrant synchronization without repeating successful LLM/embedding work. Qdrant upsert and stale deletion are not an atomic transaction across both databases. Run one local writer at a time. Sources absent from subsequent runs are not automatically deleted.

Cache identity combines the source, content digest, format and processing profile (including pipeline version and online model identifiers). Change the pipeline version when parsing, chunking or metadata rules change. For a fresh reprocessing run, choose a new database and Qdrant directory together.

## Recommended code reading order

1. `requirements.txt` — optional dependencies.
2. `cli.py` — entry point, mode selection, batch loop and error handling.
3. `documents.py` — Source, input reading, text parsing, cleaning and chunking.
4. `pipeline.py` — fingerprint, offline/online processors, structured output, SQLite Store, QdrantMirror, Pipeline.process().
5. `test_pipeline.py` — offline tests, mocked OpenAI, parser tests and optional real Qdrant tests.

## Limitations

Educational prototype, not a deployed enterprise pipeline. No OCR, legacy .doc, arbitrary document conversion, authentication, distributed workers, scheduled crawl, automatic source deletion or production-scale retry queue. File sizes and extracted text are bounded, but parsers are not sandboxed. The local databases and CLI output contain source text and metadata, so keep them private. The online APIs, live website fetching and Qdrant installation must be validated separately in the target environment. All bundled semiconductor specifications are teaching examples. For RAG answering and search algorithms see [PJ2](https://github.com/jas1123kimo/chip-manual-fastapi) and [PJ3](https://github.com/jas1123kimo/vector-search-engine).
