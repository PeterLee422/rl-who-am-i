"""
한국어 단서로 인물을 검색하고 후보별 근거 문단을 반환합니다.
- 대표 60명 기준으로 진행합니다.
"""

import argparse
import json
import re
import sqlite3
from contextlib import closing

from bm25_indexing import DIRECTORY, tokenize_ko

INDEX_TABLES = {"raw": "raw_fts", "kiwi": "kiwi_fts"}


def open_index() -> sqlite3.Connection:
    """
    프로젝트의 인물 색인을 읽기 전용으로 열기
    """
    path = DIRECTORY / "people-bm25.sqlite3"
    return sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)


def search(db: sqlite3.Connection, clue: str, index: str, limit: int = 5) -> list[dict]:
    """
    서로 다른 인물을 최상위 근거 문단의 BM25 점수 순서로 반환
    """
    table = INDEX_TABLES[index]
    terms = tokenize_ko(clue) if index == "kiwi" else re.findall(r"[^\W_]+", clue.lower())
    if not terms or limit <= 0:
        return []
    
    query = " OR ".join('"' + term.replace('"', '""') + '"' for term in dict.fromkeys(terms))
    sql = f"""
        SELECT p.person_id, p.name, f.rank, s.passage_id, s.body, p.source_url
        FROM {table} AS f
        JOIN passages AS s ON s.passage_id = f.rowid
        JOIN people AS p ON p.person_id = s.person_id
        WHERE {table} MATCH ?
        ORDER BY f.rank, s.passage_id
    """

    candidates = []
    seen = set()

    with closing(db.execute(sql, (query,))) as rows:
        for pid, name, score, passage_id, body, url in rows:
            if pid in seen:
                continue

            seen.add(pid)
            candidates.append(dict(person_id=pid, name=name, score=score, passage_id=passage_id,
                                   body=body, source_url=url))
            if len(candidates) == limit:
                break

    return candidates


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clue", help="한국어 검색 단서")
    parser.add_argument("--index", choices=INDEX_TABLES, default="kiwi")
    args = parser.parse_args()
    
    with closing(open_index()) as db:
        print(json.dumps(search(db, args.clue, args.index), ensure_ascii=False, indent=2))
