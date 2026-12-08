from neo4j import GraphDatabase
import uuid
import os
from src.config.configs import *
from src.database import MySQLConnector
from loguru import logger
from typing import List, Any, Dict, Optional
from collections import defaultdict
import json

# Node loại thuốc/chỉ định/thành phần được tạo với metadata rỗng ("{}"), chỉ node sản phẩm có metadata.
# Mọi node đều mang label :Entity nên đây là cách tách sản phẩm cho đến khi chuyển sang schema có label riêng
IS_MEDICINE = "d.metadata <> '{}'"


class Neo4j: 
    def __init__(self, uri:str = NEO4J_URI, user:str = NEO4J_USERNAME,
                 password:str = NEO4J_PASSWORD):
        
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        self.mysql_conntector = MySQLConnector()
    
    def insert_to_db(self, batch_size: int = 1000):
        """Dựng lại toàn bộ graph từ medicine_detailt: xóa graph cũ, rồi tạo node và cạnh theo batch.

        Mọi sản phẩm đều có node; sản phẩm không có chỉ định chỉ thiếu cạnh "CHỈ ĐỊNH".
        """
        # Cột đầu là id: driver MySQL hiện tại đọc sai các dòng có cột đầu rỗng
        query = ("SELECT id, name, type, assign, ingredient, specification, short_description, price, note, category_root "
                 "FROM medicine_detailt ORDER BY id")
        data = self.mysql_conntector.custom_query(query)
        if data is None:
            raise RuntimeError("Không đọc được medicine_detailt")

        nodes = {}
        relationships = set()
        no_ingredient = 0

        def node_id(key, meta_data=None):
            if key not in nodes:
                nodes[key] = (str(uuid.uuid4()), meta_data or {})
            elif meta_data and not nodes[key][1]:
                # Tên sản phẩm trùng với một node thành phần/chỉ định đã tạo trước: giữ id, gắn metadata
                nodes[key] = (nodes[key][0], meta_data)
            return nodes[key][0]

        for d in data:
            name, type, assign, ingredient = [(value or "").strip().lower() for value in d[1:5]]
            if not name:
                continue
            meta_data = dict(zip(["specification", "short_description", "price", "note", "category_root"],
                                 [value or "" for value in d[5:]]))
            source = node_id(name, meta_data)

            if type:
                relationships.add((source, node_id(type), "LOẠI THUỐC"))

            # Chỉ định nối bằng " | " vì tên có thể chứa dấu phẩy ("Viêm, đau răng").
            # Dữ liệu CSV cũ (nối bằng dấu phẩy) được đổi sang định dạng này lúc nạp vào MySQL
            for assign_object in assign.split("|"):
                assign_object = assign_object.strip()
                if assign_object:
                    relationships.add((source, node_id(assign_object), "CHỈ ĐỊNH"))

            ingredient_list = ingredient.split("\n")
            if "hàm lượng" not in ingredient_list:
                no_ingredient += 1
                continue
            keyword_wrap = ingredient_list.index("hàm lượng")
            for ingredient_object in ingredient_list[keyword_wrap+1::2]:
                ingredient_object = ingredient_object.strip()
                if ingredient_object:
                    relationships.add((source, node_id(ingredient_object), "THÀNH PHẦN"))

        node_rows = [{"id": i, "name": name, "metadata": json.dumps(meta_data, ensure_ascii=False)}
                     for name, (i, meta_data) in nodes.items()]
        rel_rows = [{"source": s, "target": t, "type": rel_type} for s, t, rel_type in relationships]

        with self.driver.session() as session:
            # Không có index thì mỗi cạnh phải quét toàn bộ node để tìm theo id
            session.run("CREATE INDEX entity_id IF NOT EXISTS FOR (n:Entity) ON (n.id)").consume()
            session.run("CALL db.awaitIndexes()").consume()

            deleted = 0
            while True:
                count = session.run("MATCH (n:Entity) WITH n LIMIT 10000 DETACH DELETE n RETURN count(*)").single()[0]
                if not count:
                    break
                deleted += count
            logger.info("Đã xóa {} node cũ", deleted)

            for i in range(0, len(node_rows), batch_size):
                session.run("UNWIND $rows AS row CREATE (:Entity {id: row.id, name: row.name, metadata: row.metadata})",
                            rows=node_rows[i:i + batch_size]).consume()
            for i in range(0, len(rel_rows), batch_size):
                session.run("UNWIND $rows AS row "
                            "MATCH (a:Entity {id: row.source}), (b:Entity {id: row.target}) "
                            "CREATE (a)-[:RELATIONSHIP {type: row.type}]->(b)",
                            rows=rel_rows[i:i + batch_size]).consume()

            saved_nodes = session.run("MATCH (n:Entity) RETURN count(n)").single()[0]
            saved_rels = session.run("MATCH (:Entity)-[r:RELATIONSHIP]->(:Entity) RETURN count(r)").single()[0]

        ok = saved_nodes == len(node_rows) and saved_rels == len(rel_rows)
        logger.log("SUCCESS" if ok else "WARNING",
                   "Neo4j: {} / {} node, {} / {} cạnh, {} sản phẩm không có thông tin thành phần",
                   saved_nodes, len(node_rows), saved_rels, len(rel_rows), no_ingredient)


    def find_medicine_exact(self, name: str) -> Optional[Dict[str, Any]]:
        """
        Find a medicine node by its exact name.
        :param name: Exact medicine name to search
        :return: Properties of the medicine node or None if not found
        """
        query = (
            'MATCH (d:Entity) '
            f'WHERE d.name = $name AND {IS_MEDICINE} '
            'RETURN d LIMIT 1'
        )
        with self.driver.session() as session:
            record = session.run(query, name=name).single()
            return dict(record["d"]) if record else None

    def find_medicine_regex(self, pattern: str, case_insensitive: bool = True) -> List[Dict[str, Any]]:
        """
        Find medicine nodes whose names match a regex or contain a substring.
        Uses Cypher regex (operator =~) or CONTAINS for substring search.
        :param pattern: Regex pattern or substring
        :param case_insensitive: If True, perform case-insensitive match
        :return: List of medicine node properties matching the pattern
        """
        # Build Cypher condition
        if case_insensitive:
            # convert both sides to lowercase for contains
            # use CONTAINS for substring fallback
            cypher = (
                'MATCH (d:Entity) '
                f'WHERE toLower(d.name) CONTAINS toLower($pattern) AND {IS_MEDICINE} '
                'RETURN d'
            )
            params = {"pattern": pattern}
        else:
            cypher = (
                'MATCH (d:Entity) '
                f'WHERE d.name =~ $pattern AND {IS_MEDICINE} '
                'RETURN d'
            )
            params = {"pattern": pattern}

        with self.driver.session() as session:
            result = session.run(cypher, **params)
            return [dict(record["d"]) for record in result]

    def find_relations(
        self,
        start_id: int,
        rel_type: str,
        direction: str = "out",
        limit: int = 100
    ) -> List[Dict[str, Any]]:
        """
        Find related nodes from a start node by relationship type.
        :param start_id: Internal Neo4j node ID (integer)
        :param rel_type: Relationship type (e.g., "CHỈ_ĐỊNH")
        :param direction: "out" for outgoing, "in" for incoming relationships
        :param limit: Maximum number of results to return
        :return: List of properties dicts for related nodes
        """
        if direction == "out":
            pattern = f"(n)-[r:RELATIONSHIP]->(m)"
        else:
            pattern = f"(m)-[r:RELATIONSHIP]->(n)"

        query = (
            f"MATCH {pattern} "
            "WHERE n.id = $id and r.type=$type "
            "RETURN m LIMIT $limit"
        )
        with self.driver.session() as session:
            result = session.run(query, id=start_id, type = rel_type, limit=limit)
            return [dict(record["m"]) for record in result]

    def find_path(
        self,
        start_id: int,
        end_id: int,
        max_hops: int = 3
    ) -> List[Dict[str, Any]]:
        """
        Find simple paths between two nodes up to a certain length.
        :param start_id: Neo4j internal ID of the start node
        :param end_id: Neo4j internal ID of the end node
        :param max_hops: Maximum number of relationships in the path
        :return: List of path dicts with nodes and relationships
        """
        query = (
            'MATCH path = (start)-[*1..$max_hops]-(end) '
            'WHERE id(start) = $start_id AND id(end) = $end_id '
            'RETURN path'
        )
        with self.driver.session() as session:
            result = session.run(
                query,
                start_id=start_id,
                end_id=end_id,
                max_hops=max_hops
            )
            paths = []
            for record in result:
                p = record["path"]
                nodes = [dict(node) for node in p.nodes]
                rels = [
                    {"type": type(rel).__name__, "properties": dict(rel)}
                    for rel in p.relationships
                ]
                paths.append({"nodes": nodes, "rels": rels})
            return paths

    def find_medicines_by_indications(
        self,
        indications: List[str],
        min_match: int = 1,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        """Tìm thuốc có cạnh CHỈ ĐỊNH tới node chứa từ khoá; match_count là số từ khoá khớp được."""
        # Tìm node chỉ định trước rồi mới đi ngược về thuốc, thay vì quét toàn bộ cạnh trong graph
        query = (
            "UNWIND $inds AS ind_key "
            "MATCH (i:Entity) WHERE toLower(i.name) CONTAINS toLower(ind_key) "
            "MATCH (d:Entity)-[:RELATIONSHIP {type: 'CHỈ ĐỊNH'}]->(i) "
            "WITH d, count(DISTINCT ind_key) AS match_count "
            "WHERE match_count >= $min_match "
            "RETURN d, match_count "
            "ORDER BY match_count DESC, d.name "
            "LIMIT $limit"
        )
        with self.driver.session() as session:
            result = session.run(query, inds=indications, min_match=min_match, limit=limit)
            recommendations = []
            for record in result:
                medicine_props = dict(record['d'])
                recommendations.append({
                    'medicine': medicine_props,
                    'match_count': record['match_count']
                })
            return recommendations



if __name__ == '__main__':
    db = Neo4j()
    # db.insert_to_db()
    # print(db.find_relations("29fb1c9c-98ae-4ec4-8ded-6b3649acc272", 'CHỈ ĐỊNH'))
    print(db.find_medicines_by_indications(['sốt', 'đau đầu'], min_match=2))