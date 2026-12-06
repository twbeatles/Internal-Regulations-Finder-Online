# -*- coding: utf-8 -*-
"""fast-anything scan workload (LIGHTER baseline, target WORKLOAD_DONE 5..8s).

Spec: docs 8000 fit, search/norm loops QUERIES*150 (=1800),
parse loop 150, highlight QUERIES*225 (=2700), chunk loop 150.
Queries: 12 kinds (see QUERIES).
"""
from __future__ import annotations

import time

from app.services.document.article_parser import ArticleParser
from app.services.document.highlighter import TextHighlighter
from app.services.document.splitter import DocumentSplitter
from app.services.search.bm25 import BM25Light
from app.services.search.normalization import (
    canonicalize_search_text,
    expand_search_text_variants,
    prepare_vector_query,
)
from rag.pipeline.chunking import build_chunks_from_text
from rag.pipeline.rerank import ChunkReranker
from rag.schemas import RetrievedChunk

QUERIES = [
    "휴가 규정 알려줘",
    "승진 소요기간 기준",
    "출장비 정산 절차 찾아줘",
    "비밀문서 보관 절차",
    "성과 평가 등급 산정 방법",
    "경조사비 지원 금액",
    "유연근무제 신청 방법",
    "징계위원회 구성 내용",
    "제5조 연차 사용 기준",
    "별표 1호 수당 지급 기준",
    "3억원 이하 계약 절차",
    "5급에서 4급 승진 3년",
]

DOC_TOPICS = [
    "휴가 규정 제{no}조 연차 사용 기준과 승인 절차",
    "승진 소요기간 기준 {years}년 최저소요연수 직급별 심사",
    "출장비 정산 절차 {money}만원 한도 증빙 제출",
    "비밀문서 보관 절차 별표 {annex}호 등급별 취급",
    "성과 평가 등급 산정 방법 상대평가 조정",
    "경조사비 지원 금액 {money}만원 경조 구분 지급",
    "유연근무제 신청 방법 사전 승인 근무시간 기록",
    "징계위원회 구성 내용 위원 {members}인 과반 의결",
    "제{no}조 연차 {days}일 별표 {annex}호 수당 {money}만원",
    "계약 절차 3억원 이하 수의계약 별지 제{annex}호 서식",
]


def make_docs(n: int = 8000) -> list[str]:
    docs: list[str] = []
    for i in range(n):
        topic = DOC_TOPICS[i % len(DOC_TOPICS)]
        docs.append(
            topic.format(
                no=(i % 50) + 1,
                years=(i % 5) + 1,
                money=((i % 30) + 1) * 10,
                annex=(i % 9) + 1,
                members=(i % 5) + 3,
                days=(i % 20) + 1,
            )
            + f" 부칙 시행일 관련 내용 사항 기준 안내 제{(i % 12) + 1}항 제{(i % 7) + 1}호"
        )
    return docs


def main() -> int:
    t_all = time.perf_counter()
    bm25 = BM25Light()
    splitter = DocumentSplitter(chunk_size=800, chunk_overlap=80)
    parser = ArticleParser()
    reranker = ChunkReranker()

    docs = make_docs(8000)
    bm25.fit(docs)

    sample_text = (
        "제5조(연차) 연차 사용 기준은 별표 1호 수당 지급 기준을 따른다.\n\n"
        "제6조(승진) 5급에서 4급 승진 3년 최저소요연수를 적용한다.\n\n"
        "부칙 이 규정은 공포일부터 시행한다.\n\n"
        "| 구분 | 금액 |\n| 경조사비 | 50만원 |\n"
    )

    # search + normalization loops: QUERIES * 150 = 1800
    n_search = len(QUERIES) * 150
    for i in range(n_search):
        q = QUERIES[i % len(QUERIES)]
        bm25.search(q, top_k=5)
        expand_search_text_variants(q)
        canonicalize_search_text(q)
        prepare_vector_query(q)

    # parse loop: 150
    for _ in range(150):
        parser.parse_articles(sample_text * 4)

    # highlight loop: QUERIES * 225 = 2700
    for i in range(len(QUERIES) * 225):
        q = QUERIES[i % len(QUERIES)]
        TextHighlighter.highlight(sample_text, q)

    # chunk loop: 150 (split + build_chunks + rerank)
    for i in range(150):
        q = QUERIES[i % len(QUERIES)]
        splitter.split(sample_text * 8)
        chunks = build_chunks_from_text(
            sample_text * 4,
            chunk_size=800,
            chunk_overlap=80,
            article_parser=parser,
            doc_splitter=splitter,
        )
        retrieved = [
            RetrievedChunk(
                doc_id=j,
                content=c.get("text", ""),
                source="workload",
                path="workload",
                file_id="workload",
                score=float(len(chunks) - j),
                article_no=str(c.get("article_no", "")),
                article_title=str(c.get("article_title", "")),
                chunk_type=str(c.get("chunk_type", "generic")),
            )
            for j, c in enumerate(chunks[:8])
        ]
        reranker.rerank(q, retrieved)

    elapsed = time.perf_counter() - t_all
    print(f"WORKLOAD_DONE seconds={elapsed:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
