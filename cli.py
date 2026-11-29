"""Batch CLI. Offline mode is the default; API and web access are explicit opt-ins."""
import argparse
import json
import logging
import os

from documents import read_source
from pipeline import OfflineProcessor, OpenAIProcessor, Pipeline, QdrantMirror, Store


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sources", nargs="+", help="Local paths or explicitly allowed HTTPS HTML URLs")
    p.add_argument("--db", default="pipeline.sqlite3")
    p.add_argument("--online", action="store_true", help="Send document excerpts/chunks to OpenAI")
    p.add_argument("--allow-web", action="store_true", help="Fetch explicitly supplied public HTTPS pages")
    p.add_argument("--qdrant-dir", help="Optional persistent local Qdrant storage directory")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.online:
        if not os.getenv("OPENAI_API_KEY"):
            p.error("Set OPENAI_API_KEY securely before using --online")
        from openai import OpenAI
        processor = OpenAIProcessor(OpenAI(timeout=30, max_retries=2),
                                    os.getenv("OPENAI_MODEL", "gpt-4.1-mini"))
    else:
        processor = OfflineProcessor()
    store = Store(args.db)
    mirror = None
    failures = 0
    results = []
    try:
        if args.qdrant_dir:
            mirror = QdrantMirror(args.qdrant_dir, processor.profile, processor.dimension)
        pipeline = Pipeline(store, processor, mirror)
        for ordinal, value in enumerate(args.sources, 1):
            try:
                result = pipeline.process(read_source(value, args.allow_web))
                logging.info("Input %d: %s (%d chunks)", ordinal, result["status"], result["chunks"])
                results.append(result)
            except Exception as exc:
                # Do not print exception bodies, which may contain API or document data.
                failures += 1
                logging.error("Input %d failed: %s", ordinal, type(exc).__name__)
                results.append({"status": "failed", "input_number": ordinal, "error": type(exc).__name__})
    finally:
        if mirror is not None:
            mirror.close()
    print(json.dumps({"documents": results, "failures": failures}, ensure_ascii=False, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
