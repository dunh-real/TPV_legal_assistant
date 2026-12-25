import re
from functools import lru_cache
from typing import Any, Optional

from neo4j import Driver, GraphDatabase

from src.core.config import get_settings
from src.models.schemas import (
    ArticleGraphResponse,
    ArticleNode,
    ChunkingResult,
    EnterpriseClauseChunk,
    EnterpriseDocMetadata,
    EnterpriseSectionNode,
    GraphNeighbor,
    SemanticGraphEdge,
)

ALLOWED_LABELS = {"LegalDocument", "Chapter", "Section", "Article", "Clause"}
ALLOWED_RELATIONS = {"REFERENCES", "AMENDS", "GUIDES", "REPLACES"}
ALLOWED_SEMANTIC_LABELS = {"Chapter", "Section", "Article"}
ALLOWED_SEMANTIC_RELATIONS = {"ALIGNED_TOPIC", "ELABORATES"}

EXCEPTION_OR_CONSEQUENCE_RE = re.compile(
    r"(không được|trái pháp luật|nghĩa vụ|trách nhiệm|bồi thường|ngoại lệ|trình tự|thủ tục|hậu quả|hủy bỏ)",
    re.IGNORECASE,
)


class Neo4jGraphClient:
    """
    Quản lý Đồ thị Pháp lý Đa tầng (4-Pillar Multi-Layer Legal Knowledge Graph) trên Neo4j:
    1. Phân cấp có hồ sơ ngữ nghĩa: LegalDocument <- Chapter <- Section <- Article <- Clause
    2. Chuỗi thứ tự lập pháp: (:Article)-[:NEXT_ARTICLE]->(:Article) bắt cặp Quy tắc - Ngoại lệ
    3. Liên kết ngữ nghĩa tự học liên văn bản: [:ALIGNED_TOPIC] (cấp Chương/Mục) & [:ELABORATES] (cấp Điều)
    4. Trung tâm khái niệm chuẩn: (:Article)-[:DEFINES_CONCEPT | :USES_CONCEPT]->(:LegalConcept)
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
            "CREATE CONSTRAINT legal_concept_id IF NOT EXISTS FOR (lc:LegalConcept) REQUIRE lc.concept_id IS UNIQUE",
            "CREATE CONSTRAINT enterprise_doc_id IF NOT EXISTS FOR (ed:EnterpriseDoc) REQUIRE ed.doc_id IS UNIQUE",
            "CREATE CONSTRAINT enterprise_sec_id IF NOT EXISTS FOR (es:EnterpriseSection) REQUIRE es.node_id IS UNIQUE",
            "CREATE CONSTRAINT enterprise_cl_id IF NOT EXISTS FOR (ec:EnterpriseClause) REQUIRE ec.node_id IS UNIQUE",
            "CREATE INDEX article_num_idx IF NOT EXISTS FOR (a:Article) ON (a.article_num)",
            "CREATE INDEX legal_doc_number_idx IF NOT EXISTS FOR (d:LegalDocument) ON (d.number)",
            "CREATE INDEX enterprise_doc_code_idx IF NOT EXISTS FOR (ed:EnterpriseDoc) ON (ed.doc_code)",
        ]
        with self.driver.session(database=self.database) as session:
            for q in queries:
                session.run(q)
        self._schema_initialized = True

    def upsert_chunking_result(self, result: ChunkingResult) -> None:
        """Ghi hàng loạt (Batch UNWIND) cấu trúc đa tầng, chuỗi NEXT_ARTICLE, LegalConcept và cạnh tham chiếu vào Neo4j."""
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

            # 2. Batch Upsert Chapters (kèm summary_text tầng Cha)
            if result.chapters:
                session.run(
                    """
                    UNWIND $chapters AS ch
                    MERGE (c:Chapter {node_id: ch.node_id})
                    SET c.doc_id = ch.doc_id,
                        c.chapter_code = ch.chapter_code,
                        c.title = ch.title,
                        c.summary_text = ch.summary_text,
                        c.order = ch.order
                    WITH c, ch
                    MATCH (d:LegalDocument {doc_id: ch.doc_id})
                    MERGE (c)-[:BELONGS_TO]->(d)
                    """,
                    chapters=[c.model_dump() for c in result.chapters],
                )

            # 3. Batch Upsert Sections (kèm summary_text tầng Cha)
            if result.sections:
                session.run(
                    """
                    UNWIND $sections AS sec
                    MERGE (s:Section {node_id: sec.node_id})
                    SET s.doc_id = sec.doc_id,
                        s.chapter_id = sec.chapter_id,
                        s.section_code = sec.section_code,
                        s.title = sec.title,
                        s.summary_text = sec.summary_text,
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

            # 5. Batch Upsert Chuỗi thứ tự lập pháp (:Article)-[:NEXT_ARTICLE]->(:Article)
            if result.next_article_edges:
                session.run(
                    """
                    UNWIND $edges AS e
                    MATCH (a1:Article {node_id: e.from_article_id})
                    MATCH (a2:Article {node_id: e.to_article_id})
                    MERGE (a1)-[r:NEXT_ARTICLE]->(a2)
                    SET r.parent_scope_id = e.parent_scope_id
                    """,
                    edges=[e.model_dump() for e in result.next_article_edges],
                )

            # 6. Batch Upsert Clauses
            if result.clauses:
                session.run(
                    """
                    UNWIND $clauses AS cl
                    MERGE (k:Clause {node_id: cl.node_id})
                    SET k.qdrant_point_id = cl.qdrant_point_id,
                        k.article_id = cl.article_id,
                        k.parent_topic_id = cl.parent_topic_id,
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

            # 7. Batch Upsert LegalConcept Nodes & DEFINES_CONCEPT / USES_CONCEPT
            if result.concepts:
                session.run(
                    """
                    UNWIND $concepts AS cp
                    MERGE (lc:LegalConcept {concept_id: cp.concept_id})
                    SET lc.term = cp.term,
                        lc.definition = cp.definition,
                        lc.defined_in_article_id = cp.defined_in_article_id,
                        lc.doc_id = cp.doc_id,
                        lc.doc_number = cp.doc_number,
                        lc.doc_title = cp.doc_title
                    """,
                    concepts=[c.model_dump() for c in result.concepts],
                )

            if result.concept_relations:
                defines_list = [r.model_dump() for r in result.concept_relations if r.relation_type == "DEFINES_CONCEPT"]
                uses_list = [r.model_dump() for r in result.concept_relations if r.relation_type == "USES_CONCEPT"]
                if defines_list:
                    session.run(
                        """
                        UNWIND $rels AS rel
                        MATCH (a:Article {node_id: rel.article_id})
                        MATCH (lc:LegalConcept {concept_id: rel.concept_id})
                        MERGE (a)-[:DEFINES_CONCEPT]->(lc)
                        """,
                        rels=defines_list,
                    )
                if uses_list:
                    session.run(
                        """
                        UNWIND $rels AS rel
                        MATCH (a:Article {node_id: rel.article_id})
                        MATCH (lc:LegalConcept {concept_id: rel.concept_id})
                        MERGE (a)-[:USES_CONCEPT]->(lc)
                        """,
                        rels=uses_list,
                    )

            # Tự động nối các Điều của văn bản mới vào các LegalConcept đã tồn tại sẵn từ các Bộ luật khác trong Neo4j
            existing_concepts = session.run(
                """
                MATCH (lc:LegalConcept)
                WHERE lc.doc_id <> $doc_id
                RETURN lc.concept_id AS concept_id, lc.term AS term
                LIMIT 500
                """,
                doc_id=doc.doc_id,
            ).data()
            if existing_concepts and result.articles:
                cross_concept_uses: list[dict[str, str]] = []
                compiled_ext = [
                    (c["concept_id"], re.compile(rf"(?<!\w){re.escape(str(c['term']).lower())}(?!\w)"))
                    for c in existing_concepts
                    if c.get("term")
                ]
                for art in result.articles:
                    low_txt = art.full_text.lower()
                    for cid, pat in compiled_ext:
                        if pat.search(low_txt):
                            cross_concept_uses.append({"article_id": art.node_id, "concept_id": cid})
                if cross_concept_uses:
                    session.run(
                        """
                        UNWIND $rels AS rel
                        MATCH (a:Article {node_id: rel.article_id})
                        MATCH (lc:LegalConcept {concept_id: rel.concept_id})
                        MERGE (a)-[:USES_CONCEPT]->(lc)
                        """,
                        rels=cross_concept_uses,
                    )

            # 8. Batch Upsert Cross-References & Inter-Document Relations (với Stub Node chờ sẵn)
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

    def upsert_semantic_edges(self, edges: list[SemanticGraphEdge]) -> int:
        """Ghi các cạnh ngữ nghĩa tự học [:ALIGNED_TOPIC] (giữa các tầng Cha) và [:ELABORATES] (giữa các Điều) vào Neo4j."""
        if not edges:
            return 0

        self.init_schema()
        grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
        count = 0
        for edge in edges:
            if (
                edge.source_label not in ALLOWED_SEMANTIC_LABELS
                or edge.target_label not in ALLOWED_SEMANTIC_LABELS
                or edge.relation_type not in ALLOWED_SEMANTIC_RELATIONS
            ):
                continue
            key = (edge.source_label, edge.target_label, edge.relation_type)
            grouped.setdefault(key, []).append(
                {
                    "source_id": edge.source_id,
                    "target_id": edge.target_id,
                    "score": round(float(edge.score), 4),
                }
            )
            count += 1

        with self.driver.session(database=self.database) as session:
            for (src_label, tgt_label, rel_type), items in grouped.items():
                cypher = f"""
                UNWIND $items AS item
                MATCH (src:{src_label} {{node_id: item.source_id}})
                MATCH (tgt:{tgt_label} {{node_id: item.target_id}})
                MERGE (src)-[r:{rel_type}]->(tgt)
                SET r.score = item.score
                """
                session.run(cypher, items=items)
        return count

    def get_related_doc_ids(self, doc_id: str) -> list[str]:
        """Lấy danh sách doc_id có quan hệ GUIDES / AMENDS với văn bản hiện tại."""
        with self.driver.session(database=self.database) as session:
            recs = session.run(
                """
                MATCH (d:LegalDocument {doc_id: $doc_id})-[:GUIDES|AMENDS]-(other:LegalDocument)
                WHERE coalesce(other.is_stub, false) = false
                RETURN DISTINCT other.doc_id AS doc_id
                """,
                doc_id=doc_id,
            )
            return [r["doc_id"] for r in recs if r.get("doc_id")]

    def fetch_articles_with_hierarchical_context(
        self,
        article_ids: list[str],
        matched_parent_topic_ids: Optional[list[str]] = None,
        expand_graph: bool = True,
    ) -> dict[str, Any]:
        """
        Truy vấn Đồ thị Đa tầng & Chấm điểm Đường đi trên Neo4j:
        1. Điều chính + Cảnh báo sửa đổi/hướng dẫn + Định nghĩa thuật ngữ từ (:LegalConcept)
        2. Top-Down: Xổ các Điều cốt lõi khi câu hỏi tổng quan khớp trúng tầng Cha (Section/Chapter)
        3. Hội tụ Cha & Chuỗi thứ tự [:NEXT_ARTICLE]: Kéo Điều anh em liền kề (Quy tắc <-> Ngoại lệ cấm)
        4. Liên kết ngữ nghĩa liên văn bản: Đi qua [:ELABORATES] và [:ALIGNED_TOPIC] giữa Luật <-> Nghị định
        5. Dẫn chiếu trực tiếp & Sửa đổi: [:REFERENCES], [:AMENDS], [:REPLACES]
        """
        matched_parent_ids = [p for p in (matched_parent_topic_ids or []) if p]
        if not article_ids and not matched_parent_ids:
            return {"primary": [], "expanded": []}

        with self.driver.session(database=self.database) as session:
            # 1. Lấy thông tin đầy đủ của các Điều chính + Định nghĩa khái niệm (:LegalConcept)
            primary_list: list[dict[str, Any]] = []
            if article_ids:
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
                    OPTIONAL MATCH (a)-[:USES_CONCEPT]->(lc:LegalConcept)
                    RETURN a AS article,
                           collect(DISTINCT CASE WHEN type(mrel) IN ['AMENDS', 'REPLACES']
                               THEN mod_doc.title + ' (' + mod_doc.number + ')' END) AS doc_amendments,
                           collect(DISTINCT CASE WHEN type(mrel) = 'GUIDES'
                               THEN mod_doc.title + ' (' + mod_doc.number + ')' END) AS doc_guides,
                           collect(DISTINCT CASE WHEN mod_art IS NOT NULL
                               THEN mod_art.heading + ' - ' + mod_art.doc_number END) AS art_amendments,
                           collect(DISTINCT CASE WHEN lc IS NOT NULL
                               THEN lc.definition END)[0..4] AS defined_concepts
                    """,
                    article_ids=article_ids,
                )
                for rec in primary_records:
                    art_props = dict(rec["article"])
                    amended_by = [x for x in (rec["doc_amendments"] + rec["art_amendments"]) if x]
                    guided_by = [x for x in rec["doc_guides"] if x]
                    concepts = [x for x in rec["defined_concepts"] if x]
                    primary_list.append(
                        {
                            "article": art_props,
                            "amended_by": amended_by,
                            "guided_by": guided_by,
                            "defined_concepts": concepts,
                        }
                    )

            expanded_by_id: dict[str, dict[str, Any]] = {}
            exclude_set = set(article_ids)

            def register_candidate(
                art_dict: dict[str, Any],
                source_type: str,
                graph_score: float,
                provenance: list[str],
            ) -> None:
                aid = str(art_dict.get("node_id") or "")
                if not aid or aid in exclude_set:
                    return
                if aid not in expanded_by_id:
                    expanded_by_id[aid] = {
                        "article": art_dict,
                        "source_type": source_type,
                        "graph_score": graph_score,
                        "referenced_from": [p for p in provenance if p],
                    }
                else:
                    cur = expanded_by_id[aid]
                    merged_prov = sorted(set(cur["referenced_from"] + [p for p in provenance if p]))
                    cur["referenced_from"] = merged_prov
                    # Cộng thưởng nhẹ khi 1 Điều được hội tụ từ nhiều đường đồ thị khác nhau
                    if graph_score > cur["graph_score"]:
                        cur["source_type"] = source_type
                    cur["graph_score"] = min(1.15, max(cur["graph_score"], graph_score) + 0.06)

            # 2. Top-Down Expansion: Mở các Điều con khi câu hỏi khớp trúng tầng Cha (Section / Chapter)
            if matched_parent_ids:
                topdown_recs = session.run(
                    """
                    UNWIND $pids AS pid
                    MATCH (p {node_id: pid})
                    WHERE (p:Section OR p:Chapter)
                    MATCH (child:Article)-[:BELONGS_TO*1..2]->(p)
                    WHERE coalesce(child.is_stub, false) = false
                      AND NOT child.node_id IN $exclude_ids
                    WITH child, p
                    ORDER BY child.order ASC
                    RETURN child AS article,
                           collect(DISTINCT p.title + ' (' + child.doc_number + ')') AS parent_titles
                    LIMIT 6
                    """,
                    pids=matched_parent_ids,
                    exclude_ids=list(exclude_set),
                )
                for rec in topdown_recs:
                    register_candidate(
                        dict(rec["article"]),
                        source_type="parent_top_down",
                        graph_score=0.72,
                        provenance=rec["parent_titles"],
                    )

            if not expand_graph or not article_ids:
                ranked = sorted(expanded_by_id.values(), key=lambda x: x["graph_score"], reverse=True)[:14]
                return {"primary": primary_list, "expanded": ranked}

            # 3. Đường A: Tham chiếu trực tiếp [:REFERENCES] & Sửa đổi [:AMENDS | :REPLACES]
            ref_and_amend_recs = session.run(
                """
                UNWIND $article_ids AS aid
                MATCH (src:Article {node_id: aid})-[:REFERENCES]->(ref:Article)
                WHERE coalesce(ref.is_stub, false) = false
                  AND NOT ref.node_id IN $article_ids
                RETURN ref AS article,
                       collect(DISTINCT src.heading + ' (' + src.doc_number + ')') AS provenance,
                       'graph_reference' AS source_type,
                       0.82 AS base_score
                LIMIT 10
                UNION
                UNWIND $article_ids AS aid
                MATCH (amending:Article)-[:AMENDS|REPLACES]->(target:Article {node_id: aid})
                WHERE coalesce(amending.is_stub, false) = false
                  AND NOT amending.node_id IN $article_ids
                RETURN amending AS article,
                       collect(DISTINCT target.heading + ' (' + target.doc_number + ')') AS provenance,
                       'graph_amendment' AS source_type,
                       0.95 AS base_score
                LIMIT 8
                """,
                article_ids=article_ids,
            )
            for rec in ref_and_amend_recs:
                register_candidate(
                    dict(rec["article"]),
                    source_type=rec["source_type"],
                    graph_score=float(rec["base_score"]),
                    provenance=rec["provenance"],
                )

            # 4. Đường B: Chuỗi liền kề [:NEXT_ARTICLE] & Hội tụ tầng Cha (Section / Chapter Convergence)
            sibling_recs = session.run(
                """
                UNWIND $article_ids AS aid
                MATCH (src:Article {node_id: aid})-[:NEXT_ARTICLE]-(adj:Article)
                WHERE coalesce(adj.is_stub, false) = false
                  AND NOT adj.node_id IN $article_ids
                OPTIONAL MATCH (adj)-[:BELONGS_TO]->(parent)<-[:BELONGS_TO]-(conv:Article)
                WHERE (parent:Section OR parent:Chapter) AND conv.node_id IN $article_ids
                WITH adj,
                     collect(DISTINCT src.heading) AS neighbor_of,
                     count(DISTINCT conv) AS parent_convergence_hits
                RETURN adj AS article,
                       neighbor_of AS provenance,
                       parent_convergence_hits AS convergence
                LIMIT 10
                """,
                article_ids=article_ids,
            )
            for rec in sibling_recs:
                art_d = dict(rec["article"])
                conv_hits = int(rec["convergence"] or 0)
                score = 0.60 + (0.14 if conv_hits >= 2 else 0.0)
                if EXCEPTION_OR_CONSEQUENCE_RE.search(str(art_d.get("heading") or "")):
                    score += 0.12
                register_candidate(
                    art_d,
                    source_type="sibling_adjacent",
                    graph_score=score,
                    provenance=[f"Liền kề cùng Mục/Chương với {p}" for p in rec["provenance"][:2]],
                )

            # 5. Đường C: Cạnh Ngữ nghĩa Liên văn bản tự học ([:ELABORATES] & Tầng Cha [:ALIGNED_TOPIC])
            semantic_recs = session.run(
                """
                UNWIND $article_ids AS aid
                MATCH (src:Article {node_id: aid})-[e:ELABORATES]-(elab:Article)
                WHERE coalesce(elab.is_stub, false) = false
                  AND NOT elab.node_id IN $article_ids
                RETURN elab AS article,
                       collect(DISTINCT src.heading + ' (' + src.doc_number + ')') AS provenance,
                       max(coalesce(e.score, 0.78)) * 0.88 AS sem_score
                LIMIT 8
                UNION
                UNWIND $article_ids AS aid
                MATCH (src:Article {node_id: aid})-[:BELONGS_TO]->(p)-[at:ALIGNED_TOPIC]-(other_p)<-[:BELONGS_TO]-(elab2:Article)
                WHERE coalesce(elab2.is_stub, false) = false
                  AND NOT elab2.node_id IN $article_ids
                  AND elab2.doc_id <> src.doc_id
                WITH elab2, p, other_p, max(coalesce(at.score, 0.78)) AS topic_score
                ORDER BY topic_score DESC, elab2.order ASC
                RETURN elab2 AS article,
                       collect(DISTINCT p.title + ' <-> ' + other_p.title) AS provenance,
                       topic_score * 0.70 AS sem_score
                LIMIT 6
                """,
                article_ids=article_ids,
            )
            for rec in semantic_recs:
                register_candidate(
                    dict(rec["article"]),
                    source_type="semantic_elaboration",
                    graph_score=float(rec["sem_score"]),
                    provenance=rec["provenance"],
                )

            ranked_expanded = sorted(
                expanded_by_id.values(),
                key=lambda x: x["graph_score"],
                reverse=True,
            )[:14]

            return {
                "primary": primary_list,
                "expanded": ranked_expanded,
            }

    def fetch_articles_with_1hop_context(
        self,
        article_ids: list[str],
        expand_graph: bool = True,
    ) -> dict[str, Any]:
        """Alias tương thích ngược: chuyển tiếp sang truy vấn đồ thị đa tầng."""
        res = self.fetch_articles_with_hierarchical_context(
            article_ids=article_ids,
            matched_parent_topic_ids=None,
            expand_graph=expand_graph,
        )
        return {
            "primary": res["primary"],
            "referenced": res["expanded"],
        }

    def find_direct_articles(
        self,
        article_nums: list[str],
        doc_number_filter: Optional[str] = None,
        limit: int = 8,
    ) -> list[dict[str, Any]]:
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
        """Xem chi tiết 1 Điều luật và tất cả các cạnh đa tầng đi/đến trong Neo4j."""
        edge_types = [
            "REFERENCES",
            "AMENDS",
            "GUIDES",
            "REPLACES",
            "NEXT_ARTICLE",
            "ELABORATES",
            "DEFINES_CONCEPT",
            "USES_CONCEPT",
            "BELONGS_TO",
            "IN_DOCUMENT",
        ]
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
                WHERE type(r) IN $edge_types
                RETURN labels(tgt)[0] AS label,
                       coalesce(tgt.node_id, tgt.doc_id, tgt.concept_id, '') AS id,
                       coalesce(tgt.heading, tgt.title, tgt.term, '') AS heading,
                       coalesce(tgt.doc_number, tgt.number, '') AS doc_number,
                       type(r) AS rel_type
                """,
                node_id=node_id,
                edge_types=edge_types,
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
                WHERE type(r) IN ['REFERENCES', 'AMENDS', 'GUIDES', 'REPLACES', 'NEXT_ARTICLE', 'ELABORATES']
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

    # ==========================================
    # Enterprise Document Graph (Kho 2 - :EnterpriseDoc)
    # ==========================================

    def upsert_enterprise_document(
        self,
        doc: EnterpriseDocMetadata,
        sections: list[EnterpriseSectionNode],
        clauses: list[EnterpriseClauseChunk],
    ) -> None:
        """Ghi cây phân cấp Tài liệu Doanh nghiệp & cạnh SUPERSEDES/AMENDS vào Neo4j."""
        self.init_schema()
        with self.driver.session(database=self.database) as session:
            session.run(
                """
                MERGE (ed:EnterpriseDoc {doc_id: $doc_id})
                SET ed.title = $title,
                    ed.doc_code = $doc_code,
                    ed.category = $category,
                    ed.department = $department,
                    ed.version = $version,
                    ed.effective_date = $effective_date,
                    ed.status = $status,
                    ed.is_stub = false
                """,
                doc_id=doc.doc_id,
                title=doc.title,
                doc_code=doc.doc_code,
                category=doc.category,
                department=doc.department,
                version=doc.version,
                effective_date=doc.effective_date,
                status=doc.status,
            )

            if sections:
                session.run(
                    """
                    UNWIND $sections AS sec
                    MERGE (es:EnterpriseSection {node_id: sec.node_id})
                    SET es.doc_id = sec.doc_id,
                        es.title = sec.title,
                        es.summary_text = sec.summary_text,
                        es.full_text = sec.full_text,
                        es.order = sec.order
                    WITH es, sec
                    MATCH (ed:EnterpriseDoc {doc_id: sec.doc_id})
                    MERGE (es)-[:BELONGS_TO]->(ed)
                    """,
                    sections=[s.model_dump() for s in sections],
                )

                # Nối cạnh thứ tự [:NEXT_SECTION] giữa các đề mục liền kề cùng tài liệu
                if len(sections) > 1:
                    next_edges = [
                        {"from_id": sections[i].node_id, "to_id": sections[i + 1].node_id}
                        for i in range(len(sections) - 1)
                    ]
                    session.run(
                        """
                        UNWIND $edges AS e
                        MATCH (s1:EnterpriseSection {node_id: e.from_id})
                        MATCH (s2:EnterpriseSection {node_id: e.to_id})
                        MERGE (s1)-[:NEXT_SECTION]->(s2)
                        """,
                        edges=next_edges,
                    )

            if clauses:
                session.run(
                    """
                    UNWIND $clauses AS cl
                    MERGE (ec:EnterpriseClause {node_id: cl.node_id})
                    SET ec.qdrant_point_id = cl.qdrant_point_id,
                        ec.section_id = cl.section_id,
                        ec.doc_id = cl.doc_id,
                        ec.raw_text = cl.raw_text,
                        ec.status = cl.status,
                        ec.order = cl.order
                    WITH ec, cl
                    MATCH (es:EnterpriseSection {node_id: cl.section_id})
                    MERGE (ec)-[:PART_OF]->(es)
                    """,
                    clauses=[c.model_dump() for c in clauses],
                )

            for old_id in doc.supersedes_doc_ids:
                session.run(
                    """
                    MATCH (new_doc:EnterpriseDoc {doc_id: $new_id})
                    MERGE (old_doc:EnterpriseDoc {doc_id: $old_id})
                    ON CREATE SET old_doc.is_stub = true
                    MERGE (new_doc)-[:SUPERSEDES]->(old_doc)
                    SET old_doc.status = 'Hết hiệu lực (Đã bị thay thế)'
                    """,
                    new_id=doc.doc_id,
                    old_id=old_id,
                )

            for target_id in doc.amends_doc_ids:
                session.run(
                    """
                    MATCH (new_doc:EnterpriseDoc {doc_id: $new_id})
                    MERGE (old_doc:EnterpriseDoc {doc_id: $target_id})
                    ON CREATE SET old_doc.is_stub = true
                    MERGE (new_doc)-[:AMENDS]->(old_doc)
                    """,
                    new_id=doc.doc_id,
                    target_id=target_id,
                )

    def fetch_enterprise_hierarchical_context(
        self,
        section_ids: list[str],
    ) -> list[dict[str, Any]]:
        """
        Kéo toàn văn Đề mục cha (:EnterpriseSection) kèm trạng thái sửa đổi/thay thế
        và Đề mục liền kề [:NEXT_SECTION] từ Neo4j.
        """
        if not section_ids:
            return []

        with self.driver.session(database=self.database) as session:
            recs = session.run(
                """
                UNWIND $section_ids AS sid
                MATCH (es:EnterpriseSection {node_id: sid})-[:BELONGS_TO]->(ed:EnterpriseDoc)
                WHERE coalesce(ed.is_stub, false) = false
                OPTIONAL MATCH (newer:EnterpriseDoc)-[rel:SUPERSEDES|AMENDS]->(ed)
                WHERE coalesce(newer.is_stub, false) = false
                RETURN es AS section,
                       ed AS doc,
                       collect(DISTINCT CASE WHEN type(rel) = 'SUPERSEDES'
                           THEN newer.title + ' (v' + newer.version + ')' END) AS superseded_by,
                       collect(DISTINCT CASE WHEN type(rel) = 'AMENDS'
                           THEN newer.title + ' (v' + newer.version + ')' END) AS amended_by
                """,
                section_ids=section_ids,
            )
            results: list[dict[str, Any]] = []
            for r in recs:
                results.append(
                    {
                        "section": dict(r["section"]),
                        "doc": dict(r["doc"]),
                        "superseded_by": [x for x in r["superseded_by"] if x],
                        "amended_by": [x for x in r["amended_by"] if x],
                    }
                )
            return results

    def delete_enterprise_document(self, doc_id: str) -> None:
        with self.driver.session(database=self.database) as session:
            session.run(
                """
                MATCH (ed:EnterpriseDoc {doc_id: $doc_id})
                OPTIONAL MATCH (es:EnterpriseSection)-[:BELONGS_TO]->(ed)
                OPTIONAL MATCH (ec:EnterpriseClause)-[:PART_OF]->(es)
                DETACH DELETE ec, es, ed
                """,
                doc_id=doc_id,
            )

    def list_documents(self) -> list[dict[str, Any]]:
        """Liệt kê tất cả Văn bản Pháp luật đã nạp trong Neo4j."""
        with self.driver.session(database=self.database) as session:
            recs = session.run(
                """
                MATCH (d:LegalDocument)
                WHERE coalesce(d.is_stub, false) = false
                OPTIONAL MATCH (a:Article)-[:IN_DOCUMENT]->(d)
                WHERE coalesce(a.is_stub, false) = false
                RETURN d.doc_id AS doc_id,
                       d.title AS title,
                       d.number AS number,
                       d.doc_type AS doc_type,
                       d.effective_date AS effective_date,
                       d.expiration_date AS status,
                       count(DISTINCT a) AS articles_count
                ORDER BY d.title ASC
                """
            )
            return [dict(r) for r in recs]


@lru_cache
def get_neo4j_client() -> Neo4jGraphClient:
    return Neo4jGraphClient()
