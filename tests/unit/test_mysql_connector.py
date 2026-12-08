"""MySQLConnector với kết nối giả: kiểm tra cách query được gửi đi và dạng kết quả trả về (B2)."""
import unittest
from unittest.mock import MagicMock

import mysql.connector
from mysql.connector.cursor import MySQLCursorDict

from src.database.mysql_connector import MySQLConnector


def make_connector():
    # Bỏ qua __init__ để không mở kết nối thật
    connector = MySQLConnector.__new__(MySQLConnector)
    connector.mydb = MagicMock()
    return connector, connector.mydb.cursor.return_value


class CustomQueryTest(unittest.TestCase):
    def test_default_returns_tuples(self):
        connector, cursor = make_connector()
        cursor.fetchall.return_value = [(42,)]

        result = connector.custom_query("SELECT COUNT(*) FROM medicine_detailt")

        self.assertEqual(result, [(42,)])
        connector.mydb.cursor.assert_called_once_with(dictionary=False)
        cursor.execute.assert_called_once_with("SELECT COUNT(*) FROM medicine_detailt")

    def test_as_dict_returns_dicts(self):
        connector, cursor = make_connector()
        cursor.fetchall.return_value = [{"COUNT(*)": 42}]

        result = connector.custom_query("SELECT COUNT(*) FROM medicine_detailt", as_dict=True)

        self.assertEqual(result, [{"COUNT(*)": 42}])
        connector.mydb.cursor.assert_called_once_with(dictionary=True)

    def test_cursor_template_returns_dicts(self):
        # split_document() và phần embedding truyền cursor_template rồi đọc row["id"]
        connector, cursor = make_connector()

        connector.custom_query("SELECT * FROM chunks WHERE id > %s LIMIT %s", (0, 10), cursor_template=MySQLCursorDict)

        connector.mydb.cursor.assert_called_once_with(dictionary=True)
        cursor.execute.assert_called_once_with("SELECT * FROM chunks WHERE id > %s LIMIT %s", (0, 10))

    def test_reconnects_and_closes_cursor(self):
        connector, cursor = make_connector()

        connector.custom_query("SELECT 1")

        connector.mydb.ping.assert_called_once_with(reconnect=True)
        cursor.close.assert_called_once()

    def test_error_returns_none_and_closes_cursor(self):
        connector, cursor = make_connector()
        cursor.execute.side_effect = mysql.connector.Error("bảng không tồn tại")

        self.assertIsNone(connector.custom_query("SELECT * FROM khong_ton_tai"))
        cursor.close.assert_called_once()

    def test_lost_connection_returns_none(self):
        connector, _ = make_connector()
        connector.mydb.ping.side_effect = mysql.connector.InterfaceError("mất kết nối")

        self.assertIsNone(connector.custom_query("SELECT 1"))


class OtherQueriesTest(unittest.TestCase):
    def test_check_exists_table(self):
        connector, cursor = make_connector()
        cursor.fetchall.return_value = [("chunks",), ("medicine_detailt",)]

        self.assertTrue(connector.check_exists_table("chunks"))
        self.assertFalse(connector.check_exists_table("web_pages"))

    def test_insert_medicine_detail_uses_columns_matching_values(self):
        # CSV cũ có ít cột hơn: chỉ chèn đúng số cột tương ứng với số giá trị
        connector, cursor = make_connector()

        connector.insert_to_medicine_detail(["Paracetamol", "Thuốc giảm đau", "Hộp 10 vỉ"])

        query, values = cursor.execute.call_args.args
        self.assertIn("(name, type, specification)", query)
        self.assertEqual(query.count("%s"), 3)
        self.assertEqual(values, ["Paracetamol", "Thuốc giảm đau", "Hộp 10 vỉ"])
        connector.mydb.commit.assert_called_once()

    def test_insert_chunks_uses_executemany(self):
        connector, cursor = make_connector()
        chunks = [("đoạn 1", "{}"), ("đoạn 2", "{}")]

        connector.insert_to_chunks(chunks)

        cursor.executemany.assert_called_once()
        self.assertEqual(cursor.executemany.call_args.args[1], chunks)
        connector.mydb.commit.assert_called_once()


if __name__ == "__main__":
    unittest.main()
