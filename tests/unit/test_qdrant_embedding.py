"""Gọi EMBEDDING_API (EMBEDDING_TYPE=api) với server giả: định dạng TEI và OpenAI-compatible, chia batch, thử lại."""
import unittest
from unittest.mock import MagicMock, patch

import requests
from langchain_core.documents import Document

import src.database.qdrant as qdrant_module

TEI_URL = "http://tei:8080/embed"
OPENAI_URL = "http://tei:8080/v1/embeddings"
DIM = 4


def response(status=200, body=None, text=""):
    r = MagicMock()
    r.status_code = status
    r.ok = status < 400
    r.json.return_value = body
    r.text = text
    return r


def tei_server(method, url, json=None, **kwargs):
    return response(body=[[0.1] * DIM for _ in json["inputs"]])


def openai_server(method, url, json=None, **kwargs):
    # Cố ý trả ngược thứ tự: client phải sắp xếp lại theo "index"
    data = [{"object": "embedding", "index": i, "embedding": [float(i)] * DIM} for i in range(len(json["input"]))]
    return response(body={"object": "list", "data": data[::-1]})


def make_store(url=TEI_URL, server=tei_server, model="bge-m3"):
    session = MagicMock()
    session.request.side_effect = server
    with patch.object(qdrant_module, "QdrantClient"), \
         patch.object(qdrant_module.requests, "Session", return_value=session):
        store = qdrant_module.QdrantVectorStore("test", embedding_model=model, embedding_api=url, embedding_type="api")
    session.request.reset_mock()  # bỏ request thăm dò lúc khởi tạo
    return store, session


def payloads(session):
    return [c.kwargs["json"] for c in session.request.call_args_list]


class FormatTest(unittest.TestCase):
    def test_tei_format(self):
        store, session = make_store()

        vectors = store.get_embedding(["a", "b"])

        self.assertEqual(store.vector_size, DIM)
        self.assertEqual(vectors, [[0.1] * DIM] * 2)
        method, url = session.request.call_args.args
        self.assertEqual((method, url), ("POST", TEI_URL))
        self.assertEqual(payloads(session), [{"inputs": ["a", "b"], "truncate": True}])

    def test_openai_compatible_format(self):
        # Lỗi cũ: lấy nguyên body["data"] nên vector là dict và vector_size = 3 (số khoá của dict)
        store, session = make_store(OPENAI_URL, openai_server)

        vectors = store.get_embedding(["a", "b", "c"])

        self.assertEqual(store.vector_size, DIM)
        self.assertEqual(vectors, [[0.0] * DIM, [1.0] * DIM, [2.0] * DIM])
        self.assertEqual(payloads(session), [{"input": ["a", "b", "c"], "model": "bge-m3"}])

    def test_openai_format_without_model_name(self):
        store, session = make_store(OPENAI_URL + "/", openai_server, model="")

        store.get_embedding("một câu")

        self.assertEqual(payloads(session), [{"input": ["một câu"]}])


class BatchingTest(unittest.TestCase):
    def test_splits_into_batches(self):
        store, session = make_store()
        sentences = [f"câu {i}" for i in range(70)]

        with patch.object(qdrant_module, "EMBEDDING_API_BATCH_SIZE", 32):
            vectors = store.get_embedding(sentences)

        self.assertEqual(len(vectors), 70)
        sent = payloads(session)
        self.assertEqual([len(p["inputs"]) for p in sent], [32, 32, 6])
        self.assertEqual([s for p in sent for s in p["inputs"]], sentences)

    def test_add_documents_uses_batched_api(self):
        store, session = make_store()
        docs = [Document(page_content=f"đoạn {i}", metadata={"name": "panadol"}) for i in range(40)]

        with patch.object(qdrant_module, "EMBEDDING_API_BATCH_SIZE", 32):
            ok = store.add_documents(docs, ids=list(range(1, 41)))

        self.assertTrue(ok)
        points = store.client.upsert.call_args.kwargs["points"]
        self.assertEqual([p.id for p in points], list(range(1, 41)))
        self.assertTrue(all(len(p.vector) == DIM for p in points))


@patch("src.craw_data.http_retry.time.sleep")
class RetryTest(unittest.TestCase):
    def test_retries_when_server_busy(self, sleep):
        store, session = make_store()
        session.request.side_effect = [response(429, text="Model is overloaded"), response(503),
                                       response(body=[[0.5] * DIM])]

        self.assertEqual(store.get_embedding(["a"]), [[0.5] * DIM])
        self.assertEqual(session.request.call_count, 3)
        self.assertEqual(sleep.call_count, 2)

    def test_retries_connection_errors(self, sleep):
        store, session = make_store()
        session.request.side_effect = [requests.ConnectionError("Connection reset by peer"),
                                       requests.Timeout("timeout"), response(body=[[0.5] * DIM])]

        self.assertEqual(store.get_embedding(["a"]), [[0.5] * DIM])

    def test_gives_up_after_all_attempts(self, sleep):
        store, session = make_store()
        session.request.side_effect = requests.ConnectionError("Connection refused")

        with self.assertRaises(requests.ConnectionError):
            store.get_embedding(["a"])
        self.assertEqual(session.request.call_count, 4)


class ErrorTest(unittest.TestCase):
    def test_client_error_shows_server_message(self):
        store, session = make_store()
        session.request.side_effect = [response(413, text='{"error":"batch size 64 > maximum allowed batch size 32"}')]

        with self.assertRaises(RuntimeError) as ctx:
            store.get_embedding(["a"])
        self.assertIn("413", str(ctx.exception))
        self.assertIn("maximum allowed batch size 32", str(ctx.exception))
        self.assertEqual(session.request.call_count, 1)  # lỗi 4xx không thử lại

    def test_wrong_number_of_vectors(self):
        store, session = make_store()
        session.request.side_effect = [response(body=[[0.1] * DIM])]

        with self.assertRaises(ValueError):
            store.get_embedding(["a", "b"])

    def test_add_documents_reports_failure(self):
        # embedding_and_insert_qdrand dựa vào False để dừng và in id chunk cần chạy lại
        store, session = make_store()
        session.request.side_effect = [response(500, text="CUDA out of memory")] * 4

        with patch("src.craw_data.http_retry.time.sleep"):
            self.assertFalse(store.add_documents([Document(page_content="a")]))
        store.client.upsert.assert_not_called()

    def test_unreachable_api_at_startup(self):
        session = MagicMock()
        session.request.side_effect = requests.ConnectionError("Connection refused")
        with patch.object(qdrant_module, "QdrantClient"), \
             patch.object(qdrant_module.requests, "Session", return_value=session), \
             patch("src.craw_data.http_retry.time.sleep"):
            with self.assertRaises(RuntimeError) as ctx:
                qdrant_module.QdrantVectorStore("test", embedding_api=TEI_URL, embedding_type="api")
        self.assertIn(TEI_URL, str(ctx.exception))

    def test_missing_api_url(self):
        with patch.object(qdrant_module, "QdrantClient"):
            with self.assertRaises(ValueError):
                qdrant_module.QdrantVectorStore("test", embedding_api="", embedding_type="api")


if __name__ == "__main__":
    unittest.main()
