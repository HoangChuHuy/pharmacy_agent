"""Neo4j với driver giả: kiểm tra Cypher được sinh ra (B7) và dữ liệu dựng graph (B3)."""
import json
import unittest
from unittest.mock import MagicMock

from src.database.neo4j_graph_db import IS_MEDICINE, Neo4j


class FakeSession:
    """Ghi lại mọi lệnh Cypher; trả về count giống Neo4j cho các câu đếm của insert_to_db."""

    def __init__(self, records=None, single=None):
        self.calls = []
        self.records = records or []
        self.single = single

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def run(self, query, **params):
        self.calls.append((query, params))
        result = MagicMock()
        result.__iter__.return_value = iter(self.records)
        if "DETACH DELETE" in query:
            result.single.return_value = [0]
        elif "RETURN count(n)" in query:
            result.single.return_value = [sum(len(p["rows"]) for q, p in self.calls if "CREATE (:Entity" in q)]
        elif "RETURN count(r)" in query:
            result.single.return_value = [sum(len(p["rows"]) for q, p in self.calls if "CREATE (a)-" in q)]
        else:
            result.single.return_value = self.single
        return result

    def rows_of(self, marker):
        return [row for q, p in self.calls if marker in q for row in p["rows"]]


def make_db(session=None, mysql_rows=None):
    db = Neo4j.__new__(Neo4j)  # bỏ qua __init__ để không kết nối Neo4j/MySQL thật
    session = session or FakeSession()
    db.driver = MagicMock()
    db.driver.session.return_value = session
    db.mysql_conntector = MagicMock()
    db.mysql_conntector.custom_query.return_value = mysql_rows
    return db, session


def medicine_row(id_, name, type_="", assign="", ingredient=""):
    # Cùng thứ tự cột với câu SELECT trong insert_to_db
    return (id_, name, type_, assign, ingredient, "Hộp 10 vỉ", f"Mô tả {name}", "10.000đ", "", "Thuốc")


class FindMedicineTest(unittest.TestCase):
    def test_regex_search_only_returns_medicine_nodes(self):
        node = {"id": "1", "name": "paracetamol", "metadata": '{"price": "10.000đ"}'}
        db, session = make_db(FakeSession(records=[{"d": node}]))

        result = db.find_medicine_regex("Para")

        query, params = session.calls[0]
        self.assertIn("CONTAINS toLower($pattern)", query)
        self.assertIn(IS_MEDICINE, query)
        self.assertEqual(params, {"pattern": "Para"})
        self.assertEqual(result, [node])

    def test_case_sensitive_search_uses_regex_and_filter(self):
        db, session = make_db()

        db.find_medicine_regex("^Para.*", case_insensitive=False)

        query, _ = session.calls[0]
        self.assertIn("=~ $pattern", query)
        self.assertIn(IS_MEDICINE, query)

    def test_exact_search(self):
        node = {"id": "1", "name": "paracetamol", "metadata": "{}"}
        db, session = make_db(FakeSession(single={"d": node}))
        self.assertEqual(db.find_medicine_exact("paracetamol"), node)
        self.assertIn(IS_MEDICINE, session.calls[0][0])

        db, _ = make_db(FakeSession(single=None))
        self.assertIsNone(db.find_medicine_exact("khong-co"))

    def test_find_relations_direction(self):
        db, session = make_db()

        db.find_relations("id-1", "CHỈ ĐỊNH")
        db.find_relations("id-1", "CHỈ ĐỊNH", direction="in")

        self.assertIn("(n)-[r:RELATIONSHIP]->(m)", session.calls[0][0])
        self.assertIn("(m)-[r:RELATIONSHIP]->(n)", session.calls[1][0])
        self.assertEqual(session.calls[0][1], {"id": "id-1", "type": "CHỈ ĐỊNH", "limit": 100})


class FindByIndicationsTest(unittest.TestCase):
    def test_query_follows_indication_edges_only(self):
        db, session = make_db()

        db.find_medicines_by_indications(["sốt", "đau đầu"], min_match=2, limit=5)

        query, params = session.calls[0]
        self.assertIn("[:RELATIONSHIP {type: 'CHỈ ĐỊNH'}]", query)
        self.assertIn("count(DISTINCT ind_key)", query)
        self.assertIn("LIMIT $limit", query)
        self.assertEqual(params, {"inds": ["sốt", "đau đầu"], "min_match": 2, "limit": 5})

    def test_maps_records(self):
        node = {"name": "panadol", "metadata": "{}"}
        db, _ = make_db(FakeSession(records=[{"d": node, "match_count": 2}]))

        result = db.find_medicines_by_indications(["sốt"])

        self.assertEqual(result, [{"medicine": node, "match_count": 2}])


class InsertToDbTest(unittest.TestCase):
    ROWS = [
        medicine_row(1, "Panadol", "Thuốc giảm đau", "Sốt | Đau đầu",
                     "Thông tin thành phần\nHàm lượng\nParacetamol\n500mg\nCafein\n65mg"),
        # Không có loại thuốc: trước đây gây KeyError
        medicine_row(2, "Efferalgan", "", "Sốt", "Hàm lượng\nParacetamol\n500mg"),
        medicine_row(3, "", "Thuốc giảm đau"),  # không có tên thì bỏ qua
    ]

    def build(self):
        db, session = make_db(mysql_rows=self.ROWS)
        db.insert_to_db()
        nodes = session.rows_of("CREATE (:Entity")
        rels = session.rows_of("CREATE (a)-")
        names = {n["id"]: n["name"] for n in nodes}
        edges = {(names[r["source"]], r["type"], names[r["target"]]) for r in rels}
        return session, nodes, edges

    def test_builds_nodes_and_edges(self):
        _, nodes, edges = self.build()

        self.assertEqual(sorted(n["name"] for n in nodes),
                         ["cafein", "efferalgan", "panadol", "paracetamol", "sốt", "thuốc giảm đau", "đau đầu"])
        self.assertEqual(edges, {
            ("panadol", "LOẠI THUỐC", "thuốc giảm đau"),
            ("panadol", "CHỈ ĐỊNH", "sốt"),
            ("panadol", "CHỈ ĐỊNH", "đau đầu"),
            ("panadol", "THÀNH PHẦN", "paracetamol"),
            ("panadol", "THÀNH PHẦN", "cafein"),
            ("efferalgan", "CHỈ ĐỊNH", "sốt"),
            ("efferalgan", "THÀNH PHẦN", "paracetamol"),
        })

    def test_only_products_have_metadata(self):
        # IS_MEDICINE dựa vào việc node không phải sản phẩm có metadata "{}"
        _, nodes, _ = self.build()
        for node in nodes:
            is_product = node["name"] in ("panadol", "efferalgan")
            self.assertEqual(node["metadata"] != "{}", is_product, node["name"])
        panadol = next(n for n in nodes if n["name"] == "panadol")
        self.assertEqual(json.loads(panadol["metadata"])["price"], "10.000đ")

    def test_rerun_deletes_old_graph_and_keeps_same_size(self):
        session1, nodes1, edges1 = self.build()
        _, nodes2, edges2 = self.build()

        queries = [q for q, _ in session1.calls]
        first_create = next(i for i, q in enumerate(queries) if "CREATE (:Entity" in q)
        self.assertTrue(any("DETACH DELETE" in q for q in queries[:first_create]))
        self.assertEqual(len(nodes1), len(nodes2))
        self.assertEqual(edges1, edges2)

    def test_mysql_error_raises(self):
        db, _ = make_db(mysql_rows=None)
        with self.assertRaises(RuntimeError):
            db.insert_to_db()


if __name__ == "__main__":
    unittest.main()
