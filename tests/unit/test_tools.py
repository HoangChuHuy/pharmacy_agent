"""4 tool của agent chạy trên Neo4j/Qdrant giả (B8)."""
import json
import unittest
from types import SimpleNamespace

from tests.helpers import import_agent_modules


tools, _ = import_agent_modules(fake_db=True)


def medicine(id_, name, short_description="", price=""):
    metadata = {"specification": "Hộp 10 vỉ", "short_description": short_description, "price": price}
    return {"id": id_, "name": name, "metadata": json.dumps(metadata, ensure_ascii=False)}


class ToolTestCase(unittest.TestCase):
    def setUp(self):
        tools.neo4j_connector.reset_mock(return_value=True, side_effect=True)
        tools.qdrant_connector.reset_mock(return_value=True, side_effect=True)
        self.neo4j = tools.neo4j_connector
        self.qdrant = tools.qdrant_connector


class SearchByNameTest(ToolTestCase):
    def test_returns_metadata_of_matches(self):
        self.neo4j.find_medicine_regex.return_value = [medicine("1", "paracetamol 500mg", "Giảm đau", "10.000đ")]

        result = tools.search_by_name.run("Paracetamol")

        self.neo4j.find_medicine_regex.assert_called_once_with("Paracetamol")
        self.assertIn("paracetamol 500mg", result)
        self.assertIn("price : 10.000đ", result)
        self.assertIn("short_description : Giảm đau", result)

    def test_limits_to_top_5(self):
        self.neo4j.find_medicine_regex.return_value = [medicine(str(i), f"thuoc-{i}") for i in range(8)]

        result = tools.search_by_name.run("thuoc")

        self.assertIn("thuoc-4", result)
        self.assertNotIn("thuoc-5", result)

    def test_no_match(self):
        self.neo4j.find_medicine_regex.return_value = []
        self.assertEqual(tools.search_by_name.run("khong-co"), "")


class SearchByQueryTest(ToolTestCase):
    def test_searches_with_full_query(self):
        # B8: trước đây chỉ lấy phần trước dấu "|" của câu truy vấn
        self.qdrant.search.return_value = [SimpleNamespace(payload={"text": "Uống sau ăn"}),
                                           SimpleNamespace(payload={"text": "Ngày 2 lần"})]

        result = tools.search_by_query.run("Cách dùng Panadol | trẻ em")

        self.qdrant.search.assert_called_once_with(query="Cách dùng Panadol | trẻ em")
        self.assertEqual(result, "Uống sau ăn\nNgày 2 lần\n")

    def test_no_result(self):
        self.qdrant.search.return_value = []
        self.assertEqual(tools.search_by_query.run("abc"), "")


class RecommendAlternativesTest(ToolTestCase):
    def setUp(self):
        super().setUp()
        target = medicine("t", "panadol", "Thuốc gốc")
        a = medicine("a", "efferalgan", "Cùng loại, chỉ định và thành phần")
        b = medicine("b", "aspirin", "Cùng loại")
        c = medicine("c", "hapacol", "Cùng thành phần")
        outgoing = {"LOẠI THUỐC": [{"id": "type"}], "CHỈ ĐỊNH": [{"id": "ind"}], "THÀNH PHẦN": [{"id": "ing"}]}
        incoming = {"type": [target, a, b], "ind": [a], "ing": [target, a, c]}

        def find_relations(start_id, rel_type, direction="out"):
            return outgoing[rel_type] if direction == "out" else incoming[start_id]

        self.neo4j.find_medicine_regex.return_value = [target]
        self.neo4j.find_relations.side_effect = find_relations

    def test_ranks_by_shared_attributes(self):
        result = tools.recommend_alternatives.run("Panadol")

        lines = result.strip().split("\n")
        self.assertTrue(lines[0].startswith("Tên: efferalgan"))  # 3 điểm
        self.assertEqual(len(lines), 3)
        self.assertNotIn("panadol", result)  # không gợi ý chính thuốc đó

    def test_unknown_medicine(self):
        self.neo4j.find_medicine_regex.return_value = []
        self.assertEqual(tools.recommend_alternatives.run("khong-co"), "")


class RecommendByIndicationsTest(ToolTestCase):
    def test_formats_results(self):
        self.neo4j.find_medicines_by_indications.return_value = [
            {"medicine": medicine("1", "panadol", "Hạ sốt"), "match_count": 2},
            {"medicine": medicine("2", "hapacol", "Giảm đau"), "match_count": 1},
        ]

        result = tools.recommend_by_indications.run({"indications": ["sốt", "đau đầu"]})

        self.neo4j.find_medicines_by_indications.assert_called_once_with(indications=["sốt", "đau đầu"], limit=5)
        lines = result.strip().split("\n")
        self.assertEqual(len(lines), 2)
        self.assertTrue(lines[0].startswith("Tên: panadol Miêu tả ngắn: Hạ sốt"))


if __name__ == "__main__":
    unittest.main()
