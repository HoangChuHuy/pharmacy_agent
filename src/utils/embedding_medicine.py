from src.database import MySQLConnector
from src.config.configs import *
from mysql.connector.cursor import MySQLCursorDict
from loguru import logger
import json
from tqdm import tqdm
from src.database.qdrant import QdrantVectorStore
from langchain_core.documents import Document
import argparse
import sys
from src.database.neo4j_graph_db import Neo4j
import pandas as pd

connector = MySQLConnector()

MAX_WORDS = 100
METADATA_KEYS = ["name", "category_root", "type", "specification", "assign", "preservation", "ingredient", "price"]
EMBEDDING_TEXT = ["short_description", "description", "usesage", "dosage", "adverseEffect", "careful"]
PAIR_DOC = ["FAQ", "rate", "QA"]


def process_overlap(text:str, max_words: int = MAX_WORDS):
    """Gộp các dòng của một mục thành chunk dưới max_words từ, mỗi chunk mang dòng tiêu đề (dòng đầu) của mục."""
    if not text:
        return []

    lines = text.split("\n")

    prefix = lines[0].strip()
    # Dòng dài hơn giới hạn được cắt theo từ để chunk không vượt quá max_words
    contents = []
    for line in lines[1:]:
        words = line.split()
        contents.extend(" ".join(words[i:i + max_words - 1]) for i in range(0, len(words), max_words - 1))

    result = []
    current = ""

    for line in contents:
        if len(current.split()) + len(line.split()) + 1 < max_words:
            current += line + " "
        else:
            if current.strip():
                result.append(f"{prefix} {current.strip()}")
            current = line + " "

    if current.strip():
        result.append(f"{prefix} {current.strip()}")

    return result

def process_qa_doc(text:str, name:str):
    if not text:
        return []
    result = []
    qa_pair = text.split("||")
    for pair in qa_pair:
        if pair:
            pair = f"Câu hỏi dành cho {name}: " + pair
            pair = pair.replace("|", "\n Trả lời: ")
            result.append(pair)
    return result


def build_chunks(medicine: dict):
    name = medicine.get('name') or "UNKOWNED"
    metadata = json.dumps({key: medicine.get(key) or "" for key in METADATA_KEYS}, ensure_ascii=False)

    texts = []
    for text_field in EMBEDDING_TEXT:
        texts.extend(name + " " + t for t in process_overlap(medicine.get(text_field)))

    texts.append(medicine.get("short_description") or "")
    FAQ, rate, QA = [medicine.get(key) or "" for key in PAIR_DOC]
    texts.extend(FAQ.split("|"))
    texts.extend(process_qa_doc(rate, name=name))
    texts.extend(process_qa_doc(QA, name=name))
    # Bỏ chunk rỗng, vd. thuốc không có FAQ
    return [(text.strip(), metadata) for text in texts if text.strip()]


def split_document(limit: int = 0):
    connector.create_table("chunks")
    # Dựng lại từ đầu để chạy lại không sinh chunk trùng; id chunk theo thứ tự id thuốc nên ổn định
    cursor = connector.mydb.cursor()
    cursor.execute("TRUNCATE TABLE chunks")
    cursor.close()

    data_length = connector.custom_query("SELECT COUNT(*) FROM medicine_detailt")[0][0]
    data_length = min(data_length, limit) if limit else data_length

    last_id, done, expected = 0, 0, 0
    progress = tqdm(total=data_length, mininterval=10)
    while done < data_length:
        data = connector.custom_query("SELECT * FROM medicine_detailt WHERE id > %s ORDER BY id LIMIT %s",
                                      (last_id, min(100, data_length - done)), cursor_template=MySQLCursorDict)
        if not data:
            break
        for medicine in data:
            chunks = build_chunks(medicine)
            connector.insert_to_chunks(chunks)
            expected += len(chunks)
        last_id = data[-1]["id"]
        done += len(data)
        progress.update(len(data))
    progress.close()

    # insert_to_chunks chỉ log lỗi nên phải đối chiếu lại số chunk đã ghi
    saved = connector.custom_query("SELECT COUNT(*) FROM chunks")[0][0]
    logger.log("SUCCESS" if saved == expected else "WARNING", "Đã chunk {} thuốc: {} / {} chunk được ghi", done, saved, expected)


def embedding_and_insert_qdrand(start_idx:int = 0, batch_size: int = 64):
    data_length = connector.custom_query("SELECT COUNT(*) FROM chunks")[0][0]

    qdrant = QdrantVectorStore(QDRANT_COLLECTION)
    qdrant.create_collection()

    # id điểm trong Qdrant = id chunk, nên chạy lại chỉ ghi đè chứ không sinh điểm trùng
    last_id = start_idx
    progress = tqdm(total=data_length, initial=min(start_idx, data_length), mininterval=10)
    while True:
        data = connector.custom_query("SELECT * FROM chunks WHERE id > %s ORDER BY id LIMIT %s",
                                      (last_id, batch_size), cursor_template=MySQLCursorDict)
        if not data:
            break
        docs = [Document(page_content=chunk.get("text", ""),
                        metadata = json.loads(chunk.get("metadata", "{}")))
                        for chunk in data]
        if not qdrant.add_documents(docs, ids=[chunk["id"] for chunk in data]):
            logger.error("Embedding lỗi sau chunk id {}, chạy lại với --embedding_index {}", last_id, last_id)
            sys.exit(1)
        last_id = data[-1]["id"]
        progress.update(len(data))
    progress.close()

    points = qdrant.client.count(QDRANT_COLLECTION, exact=True).count
    logger.log("SUCCESS" if points == data_length else "WARNING",
               "Collection {}: {} điểm / {} chunk", QDRANT_COLLECTION, points, data_length)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Script xử lý dữ liệu với tuỳ chọn.")

    parser.add_argument('--is_spliting_chunks', action='store_true',
                        help='Chia dữ liệu thành chunks hay không (bool). Bảng chunks được dựng lại từ đầu.')

    parser.add_argument('--is_embedding', action='store_true',
                        help='Embedding bảng chunks vào Qdrant hay không (bool).')

    parser.add_argument('--limit', type=int, default=0,
                        help='Chỉ chunk N thuốc đầu tiên, dùng để chạy thử (0 = tất cả).')

    parser.add_argument('--csv_file', type=str, default="",
                    help='Đường dẫn đến file dữ liệu để insert vào trong mysql')

    parser.add_argument('--embedding_index', type=int, default=0,
                        help='Bỏ qua các chunk có id <= giá trị này, dùng để chạy tiếp embedding (int).')

    parser.add_argument('--is_insert_neo4j', action='store_true',
                        help='Có insert vào Neo4j hay không (bool).')

    args = parser.parse_args()

    if args.csv_file:
        connector.create_table("medicine_detailt")
        df = pd.read_csv(args.csv_file).fillna("")
        # CSV cũ nối chỉ định bằng dấu phẩy; đổi sang " | " như dữ liệu crawl mới để Neo4j tách thống nhất
        df["assign"] = df["assign"].map(lambda a: " | ".join(x.strip() for x in str(a).split(",") if x.strip()))
        for data in tqdm(df.values):
            connector.insert_to_medicine_detail(detail_data=data[1:].tolist())
    
    if args.is_spliting_chunks:
        split_document(limit=args.limit)
    if args.is_embedding:
        embedding_and_insert_qdrand(start_idx=  args.embedding_index)
    if args.is_insert_neo4j:
        connector = Neo4j()
        connector.insert_to_db()
