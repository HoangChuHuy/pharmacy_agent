"""Query thật vào MySQL, Neo4j và Qdrant đang chạy. Chỉ đọc, không ghi hay xoá dữ liệu.

Chạy với: RUN_INTEGRATION=1 python -m unittest tests.integration.test_databases -v
"""
import os
import unittest

RUN = os.getenv("RUN_INTEGRATION") == "1"
SKIP_REASON = "Đặt RUN_INTEGRATION=1 để chạy test với DB thật"
# Từ khoá có trong dữ liệu, đổi qua biến môi trường nếu dataset khác
MEDICINE_KEYWORD = os.getenv("TEST_MEDICINE_KEYWORD", "paracetamol")
INDICATION_KEYWORD = os.getenv("TEST_INDICATION_KEYWORD", "sốt")


@unittest.skipUnless(RUN, SKIP_REASON)
class MySQLIntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from src.database import MySQLConnector
        cls.db = MySQLConnector()

    @classmethod
    def tearDownClass(cls):
        cls.db.mydb.close()

    def test_medicine_table_has_data(self):
        self.assertTrue(self.db.check_exists_table("medicine_detailt"))
        count = self.db.custom_query("SELECT COUNT(*) FROM medicine_detailt")[0][0]
        self.assertGreater(count, 0)

    def test_query_as_dict(self):
        rows = self.db.custom_query("SELECT id, name, usesage FROM medicine_detailt ORDER BY id LIMIT 3", as_dict=True)

        self.assertTrue(rows)
        self.assertIsInstance(rows[0], dict)
        self.assertEqual(set(rows[0]), {"id", "name", "usesage"})

    def test_parameterized_search_by_name(self):
        rows = self.db.custom_query("SELECT name, price FROM medicine_detailt WHERE LOWER(name) LIKE %s LIMIT 5",
                                    (f"%{MEDICINE_KEYWORD}%",), as_dict=True)

        self.assertTrue(rows, f"Không có thuốc nào tên chứa '{MEDICINE_KEYWORD}'")
        self.assertTrue(all(MEDICINE_KEYWORD in row["name"].lower() for row in rows))

    def test_bad_query_returns_none(self):
        self.assertIsNone(self.db.custom_query("SELECT * FROM bang_khong_ton_tai"))
        # Kết nối vẫn dùng được sau lỗi
        self.assertEqual(self.db.custom_query("SELECT 1")[0][0], 1)


@unittest.skipUnless(RUN, SKIP_REASON)
class Neo4jIntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from src.database.neo4j_graph_db import Neo4j
        cls.db = Neo4j()
        cls.db.driver.verify_connectivity()

    @classmethod
    def tearDownClass(cls):
        cls.db.driver.close()
        cls.db.mysql_conntector.mydb.close()

    def test_search_by_name_returns_only_medicines(self):
        nodes = self.db.find_medicine_regex(MEDICINE_KEYWORD)

        self.assertTrue(nodes, f"Không tìm thấy thuốc '{MEDICINE_KEYWORD}' trong Neo4j")
        for node in nodes:
            self.assertIn(MEDICINE_KEYWORD, node["name"].lower())
            self.assertNotEqual(node["metadata"], "{}", f"{node['name']} không phải node sản phẩm")

    def test_indication_name_is_not_returned_as_medicine(self):
        # B7: tìm theo tên chỉ định không được trả về chính node chỉ định
        names = [node["name"] for node in self.db.find_medicine_regex(INDICATION_KEYWORD)]
        self.assertNotIn(INDICATION_KEYWORD, names)

    def test_relations_of_a_medicine(self):
        medicine = self.db.find_medicine_regex(MEDICINE_KEYWORD)[0]
        related = (self.db.find_relations(medicine["id"], "LOẠI THUỐC")
                   + self.db.find_relations(medicine["id"], "CHỈ ĐỊNH")
                   + self.db.find_relations(medicine["id"], "THÀNH PHẦN"))

        self.assertTrue(related, f"{medicine['name']} không có loại thuốc, chỉ định hay thành phần nào")
        self.assertTrue(all(node["name"] and node["id"] for node in related))

    def test_find_by_indications(self):
        result = self.db.find_medicines_by_indications([INDICATION_KEYWORD], limit=5)

        self.assertTrue(result, f"Không có thuốc nào có chỉ định '{INDICATION_KEYWORD}'")
        self.assertLessEqual(len(result), 5)
        counts = [r["match_count"] for r in result]
        self.assertEqual(counts, sorted(counts, reverse=True))
        self.assertTrue(all(r["medicine"]["metadata"] != "{}" for r in result))


@unittest.skipUnless(RUN, SKIP_REASON)
class QdrantIntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from src.config.configs import QDRANT_COLLECTION
        from src.database.qdrant import QdrantVectorStore
        cls.store = QdrantVectorStore(QDRANT_COLLECTION)  # load model embedding, có thể mất vài chục giây

    def test_collection_has_points(self):
        info = self.store.get_collection_info()
        self.assertGreater(info.get("points_count") or 0, 0)

    def test_semantic_search(self):
        points = self.store.search(f"Công dụng của thuốc {MEDICINE_KEYWORD}", k=5)

        self.assertTrue(points)
        self.assertLessEqual(len(points), 5)
        self.assertTrue(all(point.payload.get("text") for point in points))


if __name__ == "__main__":
    unittest.main()
