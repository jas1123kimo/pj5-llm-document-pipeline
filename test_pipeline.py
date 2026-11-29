import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from cli import main
from documents import Source, chunk_sections, parse, read_source
from pipeline import OfflineProcessor, OpenAIProcessor, Pipeline, QdrantMirror, Store, validate_metadata


class CountingProcessor(OfflineProcessor):
    def __init__(self):
        self.analysis_calls = self.embedding_calls = 0

    def analyze(self, text):
        self.analysis_calls += 1
        return super().analyze(text)

    def embed(self, texts):
        self.embedding_calls += 1
        return super().embed(texts)


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.db_path = self.root / "state.sqlite3"
        self.store = Store(self.db_path)
        self.processor = CountingProcessor()
        self.pipeline = Pipeline(self.store, self.processor)

    def tearDown(self):
        self.tmp.cleanup()

    def source(self, text, kind=".txt"):
        return Source("file:///demo" + kind, kind, text.encode("utf-8"))

    def test_clean_html_and_chunk_overlap(self):
        source = self.source("<head>ignore</head><p>A   &amp; B</p><script>hidden</script>", ".html")
        self.assertEqual(parse(source), [("html", "A & B")])
        self.assertEqual([x["text"] for x in chunk_sections([("p", "abcdefghij")], 4, 1)],
                         ["abcd", "defg", "ghij"])
        with self.assertRaises(ValueError):
            chunk_sections([("p", "x")], 3, 3)

    def test_local_file_and_web_opt_in(self):
        path = self.root / "manual.txt"
        path.write_text("Timing slack", encoding="utf-8")
        self.assertEqual(parse(read_source(str(path))), [("document", "Timing slack")])
        with self.assertRaises(ValueError):
            read_source("https://example.com/")
        with self.assertRaises(ValueError):
            read_source("http://example.com/", allow_web=True)

    def test_incremental_skip_and_persistence(self):
        s = self.source("Timing slack and WNS.")
        first = self.pipeline.process(s)
        second = Pipeline(Store(self.db_path), self.processor).process(s)
        self.assertEqual((first["status"], second["status"]), ("processed", "skipped"))
        self.assertEqual((self.processor.analysis_calls, self.processor.embedding_calls), (1, 1))
        self.assertEqual(second["metadata"]["category"], "timing")
        self.assertEqual(len(self.store.snapshot(s.key, self.processor.profile)["chunks"][0]["vector"]), 128)

    def test_update_removes_stale_chunks(self):
        s = self.source("timing " * 300)
        self.assertGreater(self.pipeline.process(s)["chunks"], 1)
        old = {x["id"] for x in self.store.snapshot(s.key, self.processor.profile)["chunks"]}
        updated = self.source("HBM memory bandwidth.")
        result = self.pipeline.process(updated)
        new = self.store.snapshot(s.key, self.processor.profile)
        self.assertEqual((result["status"], result["chunks"]), ("processed", 1))
        self.assertEqual(new["metadata"]["category"], "memory")
        self.assertTrue(old.isdisjoint({x["id"] for x in new["chunks"]}))

    def test_processing_failure_preserves_old_snapshot(self):
        original = self.source("Routing congestion.")
        self.pipeline.process(original)
        before = self.store.snapshot(original.key, self.processor.profile)
        self.processor.embed = Mock(return_value=[[0.0] * 128])
        with self.assertRaises(ValueError):
            self.pipeline.process(self.source("New power voltage."))
        self.assertEqual(self.store.snapshot(original.key, self.processor.profile), before)

    def test_mirror_retry_without_repeat_api_work(self):
        s = self.source("Power voltage.")
        mirror = Mock()
        mirror.sync.side_effect = [RuntimeError("sync failed"), None]
        pipeline = Pipeline(self.store, self.processor, mirror)
        with self.assertRaises(RuntimeError):
            pipeline.process(s)
        result = pipeline.process(s)
        self.assertEqual(result["status"], "skipped")
        self.assertTrue(result["qdrant_synced"])
        self.assertEqual(self.processor.embedding_calls, 1)
        self.assertEqual(mirror.sync.call_count, 2)

    def test_metadata_contract(self):
        with self.assertRaises(ValueError):
            validate_metadata({"category": "invalid", "summary": "a", "keywords": []})
        metadata = validate_metadata({"category": "timing", "summary": " OK ", "keywords": ["WNS", "WNS"]})
        self.assertEqual(metadata, {"category": "timing", "summary": "OK", "keywords": ["WNS"]})

    def test_openai_processor_mock(self):
        client = Mock()
        client.responses.create.return_value = SimpleNamespace(
            status="completed", output_text='{"category":"timing","summary":"Slack","keywords":["WNS"]}')
        p = OpenAIProcessor(client, "mock-model")
        self.assertEqual(validate_metadata(p.analyze("WNS"))["category"], "timing")
        self.assertTrue(client.responses.create.call_args.kwargs["text"]["format"]["strict"])
        client.embeddings.create.return_value = SimpleNamespace(data=[
            SimpleNamespace(index=1, embedding=[2.0]), SimpleNamespace(index=0, embedding=[1.0])])
        self.assertEqual(p.embed(["a", "b"]), [[1.0], [2.0]])
        with self.assertRaises(ValueError):
            p.embed(["a"])

    def test_batch_continues_after_failure(self):
        path = self.root / "good.txt"
        path.write_text("DRAM memory", encoding="utf-8")
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code = main(["--db", str(self.db_path), str(self.root / "missing.txt"), str(path)])
        result = json.loads(output.getvalue())
        self.assertEqual(code, 1)
        self.assertEqual(result["failures"], 1)
        self.assertEqual([x["status"] for x in result["documents"]], ["failed", "processed"])

    @unittest.skipUnless(importlib.util.find_spec("docx"), "python-docx not installed")
    def test_docx_paragraphs_and_tables(self):
        from docx import Document
        doc = Document()
        doc.add_paragraph("Timing  slack")
        doc.add_table(rows=1, cols=1).cell(0, 0).text = "WNS"
        buf = io.BytesIO()
        doc.save(buf)
        self.assertEqual(parse(Source("file:///demo.docx", ".docx", buf.getvalue())),
                         [("paragraphs", "Timing slack"), ("table:1", "WNS")])

    @unittest.skipUnless(importlib.util.find_spec("pypdf"), "pypdf not installed")
    def test_pdf_page_label(self):
        from pypdf import PdfWriter
        from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
        writer = PdfWriter()
        page = writer.add_blank_page(width=300, height=300)
        font = DictionaryObject({NameObject("/Type"): NameObject("/Font"),
                                 NameObject("/Subtype"): NameObject("/Type1"),
                                 NameObject("/BaseFont"): NameObject("/Helvetica")})
        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})})
        stream = DecodedStreamObject()
        stream.set_data(b"BT /F1 12 Tf 20 100 Td (Timing slack) Tj ET")
        page[NameObject("/Contents")] = writer._add_object(stream)
        buf = io.BytesIO()
        writer.write(buf)
        self.assertEqual(parse(Source("file:///demo.pdf", ".pdf", buf.getvalue())),
                         [("page:1", "Timing slack")])

    @unittest.skipUnless(importlib.util.find_spec("qdrant_client"), "Qdrant not installed")
    def test_real_qdrant_mirror_replaces_points(self):
        mirror = QdrantMirror(self.root / "qdrant", self.processor.profile, self.processor.dimension)
        try:
            pipeline = Pipeline(self.store, self.processor, mirror)
            s = self.source("timing " * 300)
            first = pipeline.process(s)
            self.assertEqual(mirror.client.count(mirror.collection, exact=True).count, first["chunks"])
            pipeline.process(self.source("Memory HBM."))
            self.assertEqual(mirror.client.count(mirror.collection, exact=True).count, 1)
            rows, _ = mirror.client.scroll(mirror.collection, limit=10)
            self.assertEqual(rows[0].payload["text"], "Memory HBM.")
        finally:
            mirror.close()


if __name__ == "__main__":
    unittest.main()
