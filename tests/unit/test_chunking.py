"""Chunk dữ liệu thuốc trước khi embedding (B1) và đọc theo trang từ MySQL."""
import json
import unittest
from unittest.mock import MagicMock, patch

import src.database


# embedding_medicine.py mở kết nối MySQL ngay lúc import, nên thay bằng MagicMock
with patch.object(src.database, "MySQLConnector", MagicMock):
    from src.utils import embedding_medicine as em


MEDICINE = {
    "id": 7,
    "name": "Panadol",
    "type": "Thuốc giảm đau",
    "price": "10.000đ",
    "short_description": "Giảm đau, hạ sốt",
    "description": "Mô tả\nPanadol là thuốc giảm đau.",
    "usesage": "Công dụng\nĐiều trị sốt và đau đầu.",
    "dosage": "Liều dùng\nNgười lớn uống 1 viên mỗi lần.",
    "adverseEffect": "",
    "careful": None,
    "FAQ": "Panadol là gì?|Uống lúc nào?",
    "rate": "Thuốc tốt không?|Rất tốt||",
    "QA": "",
}


class ProcessOverlapTest(unittest.TestCase):
    def test_empty_text(self):
        self.assertEqual(em.process_overlap(""), [])
        self.assertEqual(em.process_overlap(None), [])

    def test_each_chunk_has_prefix_and_respects_limit(self):
        text = "Liều dùng\n" + "\n".join(f"dòng {i} " + "từ " * 30 for i in range(10))

        chunks = em.process_overlap(text, max_words=50)

        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertTrue(chunk.startswith("Liều dùng "))
            self.assertLessEqual(len(chunk.split()) - 2, 50)  # trừ 2 từ của dòng tiêu đề

    def test_long_line_is_split(self):
        chunks = em.process_overlap("Mô tả\n" + "từ " * 250, max_words=100)
        self.assertEqual(len(chunks), 3)


class ProcessQaDocTest(unittest.TestCase):
    def test_formats_question_and_answer(self):
        result = em.process_qa_doc("Có dùng cho trẻ em không?|Có, theo liều bác sĩ||Uống lúc đói?|Không", name="Panadol")

        self.assertEqual(result, [
            "Câu hỏi dành cho Panadol: Có dùng cho trẻ em không?\n Trả lời: Có, theo liều bác sĩ",
            "Câu hỏi dành cho Panadol: Uống lúc đói?\n Trả lời: Không",
        ])

    def test_empty(self):
        self.assertEqual(em.process_qa_doc("", name="Panadol"), [])


class BuildChunksTest(unittest.TestCase):
    def test_usage_section_is_chunked(self):
        # B1: cột "usesage" từng bị viết sai nên phần công dụng không được chunk
        texts = [text for text, _ in em.build_chunks(MEDICINE)]
        self.assertIn("Panadol Công dụng Điều trị sốt và đau đầu.", texts)

    def test_contains_every_text_section(self):
        texts = [text for text, _ in em.build_chunks(MEDICINE)]

        self.assertIn("Panadol Liều dùng Người lớn uống 1 viên mỗi lần.", texts)
        self.assertIn("Panadol Mô tả Panadol là thuốc giảm đau.", texts)
        self.assertIn("Panadol là gì?", texts)
        self.assertIn("Câu hỏi dành cho Panadol: Thuốc tốt không?\n Trả lời: Rất tốt", texts)

    def test_no_empty_chunks_and_metadata_keys(self):
        chunks = em.build_chunks(MEDICINE)

        self.assertTrue(all(text.strip() for text, _ in chunks))
        metadata = json.loads(chunks[0][1])
        self.assertEqual(set(metadata), set(em.METADATA_KEYS))
        self.assertEqual(metadata["price"], "10.000đ")
        self.assertEqual(metadata["specification"], "")  # thiếu cột thì để chuỗi rỗng


class SplitDocumentTest(unittest.TestCase):
    def test_pages_through_medicines_by_id(self):
        connector = MagicMock()
        second = dict(MEDICINE, id=9, name="Efferalgan")
        saved = len(em.build_chunks(MEDICINE)) + len(em.build_chunks(second))
        # Lần lượt: đếm thuốc, trang 1, trang 2 (rỗng), đếm chunk đã ghi
        connector.custom_query.side_effect = [[(5,)], [MEDICINE, second], [], [(saved,)]]

        with patch.object(em, "connector", connector):
            em.split_document()

        page_calls = [c for c in connector.custom_query.call_args_list if "WHERE id > %s" in c.args[0]]
        # Dòng phải đọc dạng dict vì split_document dùng row["id"]
        self.assertTrue(all("cursor_template" in c.kwargs for c in page_calls))
        self.assertEqual(page_calls[0].args[1], (0, 5))
        self.assertEqual(page_calls[1].args[1], (9, 3))
        self.assertEqual(connector.insert_to_chunks.call_count, 2)

    def test_limit(self):
        connector = MagicMock()
        connector.custom_query.side_effect = [[(500,)], [MEDICINE], [(0,)]]

        with patch.object(em, "connector", connector):
            em.split_document(limit=1)

        self.assertEqual(connector.insert_to_chunks.call_count, 1)


if __name__ == "__main__":
    unittest.main()
