from functools import lru_cache
from typing import Any, Optional

from neo4j import Driver, GraphDatabase

from src.core.config import get_settings
from src.models.schemas import (
    ArticleGraphResponse,
    ArticleNode,
    ChunkingResult,
    GraphNeighbor,
)

ALLOWED_LABELS = {"LegalDocument", "Article", "Clause"}
ALLOWED_RELATIONS = {"REFERENCES", "AMENDS", "GUIDES", "REPLACES"}


class Neo4jGraphClient:
    """
    Quản lý Legal Knowledge Graph trên Neo4j:
    - Lưu cấu trúc phân cấp: LegalDocument <- Chapter <- Section <- Article <- Clause
    - Lưu mạng lưới tham chiếu & hiệu lực: REFERENCES, AMENDS, GUIDES, REPLACES
    - Hỗ trợ mở rộng ngữ cảnh 1-hop tốc độ cao (~10-20ms) phục vụ GraphRAG.
    """

    def __init__(
        self,
        uri: Optional[str] = None,
        user: Optional[str] = None,
        password: Optional[str] = None,
        database: Optional[str] = None,
    ):
        settings = get_settings()
        self.uri = uri or settings.neo4j_uri
        self.user = user or settings.neo4j_user
        self.password = password or settings.neo4j_password
        self.database = database or settings.neo4j_database
        self._driver: Optional[Driver] = None
        self._schema_initialized = False

    @property
    def driver(self) -> Driver:
        if self._driver is None:
            self._driver = GraphDatabase.driver(self.uri, auth=(self.user, self.password))
        return self._driver

    def close(self) -> None:
        if self._driver is not None:
            self._driver.close()
            self._driver = None

    def ping(self) -> bool:
        try:
            self.driver.verify_connectivity()
            return True
        except Exception:
            return False

    def init_schema(self) -> None:
        if self._schema_initialized:
            return

        queries = [
            "CREATE CONSTRAINT legal_doc_id IF NOT EXISTS FOR (d:LegalDocument) REQUIRE d.doc_id IS UNIQUE",
            "CREATE CONSTRAINT chapter_node_id IF NOT EXISTS FOR (c:Chapter) REQUIRE c.node_id IS UNIQUE",
            "CREATE CONSTRAINT section_node_id IF NOT EXISTS FOR (s:Section) REQUIRE s.node_id IS UNIQUE",
            "CREATE CONSTRAINT article_node_id IF NOT EXISTS FOR (a:Article) REQUIRE a.node_id IS UNIQUE",
            "CREATE CONSTRAINT clause_node_id IF NOT EXISTS FOR (cl:Clause) REQUIRE cl.node_id IS UNIQUE",
            "CREATE INDEX article_num_idx IF NOT EXISTS FOR (a:Article) ON (a.article_num)",
            "CREATE INDEX legal_doc_number_idx IF NOT EXISTS FOR (d:LegalDocument) ON (d.number)",
        ]
        with self.driver.session(database=self.database) as session:
            for q in queries:
                session.run(q)
        self._schema_initialized = True

    def upsert_chunking_result(self, result: ChunkingResult) -> None:
        """Ghi hàng loạt (Batch UNWIND) toàn bộ cấu trúc văn bản luật và cạnh quan hệ vào Neo4j."""
        self.init_schema()
        doc = result.document

        with self.driver.session(database=self.database) as session:
            # 1. Upsert LegalDocument
            session.run(
                """
                MERGE (d:LegalDocument {doc_id: $doc_id})
                SET d.title = $title,
                    d.number = $number,
                    d.doc_type = $doc_type,
                    d.promulgation_date = $promulgation_date,
                    d.effective_date = $effective_date,
                    d.expiration_date = $expiration_date,
                    d.update_date = $update_date,
                    d.is_stub = false
                """,
                **doc.model_dump(
                    include={
                        "doc_id",
                        "title",
                        "number",
                        "doc_type",
                        "promulgation_date",
                        "effective_date",
                        "expiration_date",
                        "update_date",
                    }
                ),
            )

            # 2. Batch Upsert Chapters
            if result.chapters:
                session.run(
                    """
                    UNWIND $chapters AS ch
                    MERGE (c:Chapter {node_id: ch.node_id})
                    SET c.doc_id = ch.doc_id,
                        c.chapter_code = ch.chapter_code,
                        c.title = ch.title,
                        c.order = ch.order
                    WITH c, ch
                    MATCH (d:LegalDocument {doc_id: ch.doc_id})
                    MERGE (c)-[:BELONGS_TO]->(d)
                    """,
                    chapters=[c.model_dump() for c in result.chapters],
                )

            # 3. Batch Upsert Sections
            if result.sections:
                session.run(
                    """
                    UNWIND $sections AS sec
                    MERGE (s:Section {node_id: sec.node_id})
                    SET s.doc_id = sec.doc_id,
                        s.chapter_id = sec.chapter_id,
                        s.section_code = sec.section_code,
                        s.title = sec.title,
                        s.order = sec.order
                    WITH s, sec
                    OPTIONAL MATCH (c:Chapter {node_id: sec.chapter_id})
                    OPTIONAL MATCH (d:LegalDocument {doc_id: sec.doc_id})
                    FOREACH (_ IN CASE WHEN c IS NOT NULL THEN [1] ELSE [] END |
                        MERGE (s)-[:BELONGS_TO]->(c)
                    )
                    FOREACH (_ IN CASE WHEN c IS NULL AND d IS NOT NULL THEN [1] ELSE [] END |
                        MERGE (s)-[:BELONGS_TO]->(d)
                    )
                    """,
                    sections=[s.model_dump() for s in result.sections],
                )

            # 4. Batch Upsert Articles
            if result.articles:
                session.run(
                    """
                    UNWIND $articles AS art
                    MERGE (a:Article {node_id: art.node_id})
                    SET a.doc_id = art.doc_id,
                        a.doc_number = art.doc_number,
                        a.doc_title = art.doc_title,
                        a.chapter_id = art.chapter_id,
                        a.chapter_title = art.chapter_title,
                        a.section_id = art.section_id,
                        a.section_title = art.section_title,
                        a.article_num = art.article_num,
                        a.heading = art.heading,
                        a.full_text = art.full_text,
                        a.word_count = art.word_count,
                        a.is_oversized = art.is_oversized,
                        a.status = art.status,
                        a.order = art.order,
                        a.is_stub = false
                    WITH a, art
                    MATCH (d:LegalDocument {doc_id: art.doc_id})
                    MERGE (a)-[:IN_DOCUMENT]->(d)
                    WITH a, art, d
                    OPTIONAL MATCH (s:Section {node_id: art.section_id})
                    OPTIONAL MATCH (c:Chapter {node_id: art.chapter_id})
                    FOREACH (_ IN CASE WHEN s IS NOT NULL THEN [1] ELSE [] END |
                        MERGE (a)-[:BELONGS_TO]->(s)
                    )
                    FOREACH (_ IN CASE WHEN s IS NULL AND c IS NOT NULL THEN [1] ELSE [] END |
                        MERGE (a)-[:BELONGS_TO]->(c)
                    )
                    FOREACH (_ IN CASE WHEN s IS NULL AND c IS NULL THEN [1] ELSE [] END |
                        MERGE (a)-[:BELONGS_TO]->(d)
                    )
                    """,
                    articles=[a.model_dump() for a in result.articles],
                )

            # 5. Batch Upsert Clauses
            if result.clauses:
                session.run(
                    """
                    UNWIND $clauses AS cl
                    MERGE (k:Clause {node_id: cl.node_id})
                    SET k.qdrant_point_id = cl.qdrant_point_id,
                        k.article_id = cl.article_id,
                        k.doc_id = cl.doc_id,
                        k.doc_number = cl.doc_number,
                        k.clause_label = cl.clause_label,
                        k.raw_text = cl.raw_text,
                        k.status = cl.status,
                        k.order = cl.order
                    WITH k, cl
                    MATCH (a:Article {node_id: cl.article_id})
                    MERGE (k)-[:PART_OF]->(a)
                    """,
                    clauses=[c.model_dump() for c in result.clauses],
                )

            # 6. Batch Upsert Cross-References & Inter-Document Relations (với Stub Node chờ sẵn)
            grouped: dict[tuple[str, str, str], list[dict[str, str]]] = {}
            for rel in result.relations:
                if (
                    rel.source_label not in ALLOWED_LABELS
                    or rel.target_label not in ALLOWED_LABELS
                    or rel.relation_type not in ALLOWED_RELATIONS
                ):
                    continue
                key = (rel.source_label, rel.target_label, rel.relation_type)
                grouped.setdefault(key, []).append(
                    {
                        "source_id": rel.source_id,
                        "target_id": rel.target_id,
                        "raw_mention": rel.raw_mention,
                    }
                )

            for (src_label, tgt_label, rel_type), items in grouped.items():
                src_key = "doc_id" if src_label == "LegalDocument" else "node_id"
                tgt_key = "doc_id" if tgt_label == "LegalDocument" else "node_id"
                cypher = f"""
                UNWIND $items AS item
                MATCH (src:{src_label} {{{src_key}: item.source_id}})
                MERGE (tgt:{tgt_label} {{{tgt_key}: item.target_id}})
                ON CREATE SET tgt.is_stub = true
                MERGE (src)-[r:{rel_type}]->(tgt)
                SET r.raw_mention = item.raw_mention
                """
                session.run(cypher, items=items)

    def fetch_articles_with_1hop_context(
        self,
        article_ids: list[str],
        expand_graph: bool = True,
    ) -> dict[str, Any]:
        """
        Truy xuất toàn văn các Điều chính từ Neo4j và mở rộng 1-hop lấy:
        - Các Điều được tham chiếu trực tiếp ([:REFERENCES])
        - Thông tin văn bản/điều luật sửa đổi, hướng dẫn, thay thế (<-[:AMENDS|:REPLACES|:GUIDES]-)
        """
        if not article_ids:
            return {"primary": [], "referenced": [], "amendments": []}

        with self.driver.session(database=self.database) as session:
            primary_records = session.run(
                """
                UNWIND $article_ids AS aid
                MATCH (a:Article {node_id: aid})
                WHERE coalesce(a.is_stub, false) = false
                OPTIONAL MATCH (a)-[:IN_DOCUMENT]->(d:LegalDocument)
                OPTIONAL MATCH (mod_doc:LegalDocument)-[mrel:AMENDS|REPLACES|GUIDES]->(d)
                WHERE coalesce(mod_doc.is_stub, false) = false
                OPTIONAL MATCH (mod_art:Article)-[arel:AMENDS|REPLACES]->(a)
                WHERE coalesce(mod_art.is_stub, false) = false
                RETURN a AS article,
                       collect(DISTINCT CASE WHEN type(mrel) IN ['AMENDS', 'REPLACES']
                           THEN mod_doc.title + ' (' + mod_doc.number + ')' END) AS doc_amendments,
                       collect(DISTINCT CASE WHEN type(mrel) = 'GUIDES'
                           THEN mod_doc.title + ' (' + mod_doc.number + ')' END) AS doc_guides,
                       collect(DISTINCT CASE WHEN mod_art IS NOT NULL
                           THEN mod_art.heading + ' - ' + mod_art.doc_number END) AS art_amendments
                """,
                article_ids=article_ids,
            )

            primary_list: list[dict[str, Any]] = []
            for rec in primary_records:
                art_props = dict(rec["article"])
                amended_by = [x for x in (rec["doc_amendments"] + rec["art_amendments"]) if x]
                guided_by = [x for x in rec["doc_guides"] if x]
                primary_list.append(
                    {
                        "article": art_props,
                        "amended_by": amended_by,
                        "guided_by": guided_by,
                    }
                )

            if not expand_graph:
                return {"primary": primary_list, "referenced": [], "amendments": []}

            # Mở rộng 1-hop: các Điều được dẫn chiếu hoặc các Điều mới sửa đổi trực tiếp Điều hiện tại
            neighbor_records = session.run(
                """
                UNWIND $article_ids AS aid
                MATCH (src:Article {node_id: aid})
                MATCH (src)-[r:REFERENCES]->(ref:Article)
                WHERE coalesce(ref.is_stub, false) = false
                  AND NOT ref.node_id IN $article_ids
                RETURN ref AS article,
                       collect(DISTINCT src.heading + ' (' + src.doc_number + ')') AS referenced_from,
                       'graph_reference' AS source_type
                LIMIT 15
                UNION
                UNWIND $article_ids AS aid
                MATCH (target:Article {node_id: aid})
                MATCH (amending:Article)-[r:AMENDS|REPLACES]->(target)
                WHERE coalesce(amending.is_stub, false) = false
                  AND NOT amending.node_id IN $article_ids
                RETURN amending AS article,
                       collect(DISTINCT target.heading + ' (' + target.doc_number + ')') AS referenced_from,
                       'graph_amendment' AS source_type
                LIMIT 10
                """,
                article_ids=article_ids,
            )

            referenced_list: list[dict[str, Any]] = []
            for rec in neighbor_records:
                referenced_list.append(
                    {
                        "article": dict(rec["article"]),
                        "referenced_from": [x for x in rec["referenced_from"] if x],
                        "source_type": rec["source_type"],
                    }
                )

            return {
                "primary": primary_list,
                "referenced": referenced_list,
            }

    def find_direct_articles(
        self,
        article_nums: list[str],
        doc_number_filter: Optional[str] = None,
        limit: int = 8,
    ) -> list[dict[str, Any]]:
        """Tra cứu thẳng Điều luật trong Neo4j khi câu hỏi nhắc đích danh 'Điều 36'."""
        if not article_nums:
            return []

        cleaned_nums = [n.lower().strip() for n in article_nums if n.strip()]
        with self.driver.session(database=self.database) as session:
            if doc_number_filter:
                records = session.run(
                    """
                    UNWIND $nums AS num
                    MATCH (a:Article {article_num: num})
                    WHERE coalesce(a.is_stub, false) = false
                      AND toUpper(a.doc_number) CONTAINS toUpper($doc_num)
                    RETURN a AS article
                    LIMIT $limit
                    """,
                    nums=cleaned_nums,
                    doc_num=doc_number_filter.strip(),
                    limit=limit,
                )
            else:
                records = session.run(
                    """
                    UNWIND $nums AS num
                    MATCH (a:Article {article_num: num})
                    WHERE coalesce(a.is_stub, false) = false
                    RETURN a AS article
                    LIMIT $limit
                    """,
                    nums=cleaned_nums,
                    limit=limit,
                )
            return [dict(r["article"]) for r in records]

    def get_article_graph(self, node_id: str) -> Optional[ArticleGraphResponse]:
        """Xem chi tiết 1 Điều luật và tất cả các cạnh đi/đến trong Neo4j."""
        with self.driver.session(database=self.database) as session:
            art_rec = session.run(
                """
                MATCH (a:Article {node_id: $node_id})
                WHERE coalesce(a.is_stub, false) = false
                RETURN a AS article
                """,
                node_id=node_id,
            ).single()

            if not art_rec:
                return None

            article_node = ArticleNode(**dict(art_rec["article"]))

            out_recs = session.run(
                """
                MATCH (a:Article {node_id: $node_id})-[r]->(tgt)
                WHERE type(r) IN ['REFERENCES', 'AMENDS', 'GUIDES', 'REPLACES', 'BELONGS_TO', 'IN_DOCUMENT']
                RETURN labels(tgt)[0] AS label,
                       coalesce(tgt.node_id, tgt.doc_id, '') AS id,
                       coalesce(tgt.heading, tgt.title, '') AS heading,
                       coalesce(tgt.doc_number, tgt.number, '') AS doc_number,
                       type(r) AS rel_type
                """,
                node_id=node_id,
            )
            outgoing = [
                GraphNeighbor(
                    node_id=r["id"],
                    label=r["label"],
                    heading=r["heading"],
                    doc_number=r["doc_number"],
                    relation_type=r["rel_type"],
                    direction="OUTGOING",
                )
                for r in out_recs
            ]

            in_recs = session.run(
                """
                MATCH (src)-[r]->(a:Article {node_id: $node_id})
                WHERE type(r) IN ['REFERENCES', 'AMENDS', 'GUIDES', 'REPLACES']
                RETURN labels(src)[0] AS label,
                       coalesce(src.node_id, src.doc_id, '') AS id,
                       coalesce(src.heading, src.title, '') AS heading,
                       coalesce(src.doc_number, src.number, '') AS doc_number,
                       type(r) AS rel_type
                """,
                node_id=node_id,
            )
            incoming = [
                GraphNeighbor(
                    node_id=r["id"],
                    label=r["label"],
                    heading=r["heading"],
                    doc_number=r["doc_number"],
                    relation_type=r["rel_type"],
                    direction="INCOMING",
                )
                for r in in_recs
            ]

            return ArticleGraphResponse(
                article=article_node,
                outgoing_relations=outgoing,
                incoming_relations=incoming,
            )


@lru_cache
def get_neo4j_client() -> Neo4jGraphClient:
    return Neo4jGraphClient()
