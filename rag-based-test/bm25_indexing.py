"""문단 단위로 BM25 색인을 구축해 SQLite에 저장한다."""

import json
import re
import sqlite3
from contextlib import closing
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

from kiwipiepy import Kiwi

DIRECTORY = Path(__file__).resolve().parent
CONTENT_TAGS = {"NNG", "NNP", "NNB", "NR", "VV", "VA", "SL", "SH", "SN", "XR"}
SCHEMA = """
CREATE TABLE people (
    person_id TEXT PRIMARY KEY, name TEXT NOT NULL, category TEXT NOT NULL,
    is_international INTEGER NOT NULL, source_url TEXT NOT NULL
);
CREATE TABLE passages (
    passage_id INTEGER PRIMARY KEY,
    person_id TEXT NOT NULL REFERENCES people(person_id),
    paragraph_number INTEGER NOT NULL, body TEXT NOT NULL,
    UNIQUE(person_id, paragraph_number)
);
CREATE VIRTUAL TABLE raw_fts USING fts5(name, body, content='', tokenize='unicode61');
CREATE VIRTUAL TABLE kiwi_fts USING fts5(name, body, content='', tokenize='unicode61');
"""


@cache
def _kiwi() -> Kiwi:
    return Kiwi(num_workers=1)


def tokenize_ko(text: str) -> list[str]:
    """
    Indexing과 query에 사용할 형태소를 추출하고 각 형태소의 출현 횟수를 유지한다.
    """
    return [
        token.form.casefold()
        for token in _kiwi().tokenize(text)
        if token.tag.split("-")[0] in CONTENT_TAGS
    ]


def build_index(roster_path: Path, corpus_path: Path, output: Path) -> tuple[int, int]:
    people = json.loads(roster_path.read_text(encoding="utf-8"))["people"]
    roster = {person["id"]: person for person in people}
    if not roster or len(roster) != len(people):
        raise ValueError("인물 명단이 비었거나 ID가 중복되었습니다.")

    seen = set()
    passage_count = 0
    with TemporaryDirectory(dir=output.parent) as temp:
        database = Path(temp) / "index.sqlite3"
        with closing(sqlite3.connect(database)) as db, db:
            db.execute("PRAGMA foreign_keys = ON")
            db.executescript(SCHEMA)
            with corpus_path.open(encoding="utf-8") as corpus:
                for line in corpus:
                    doc = json.loads(line)
                    pid = doc["person_id"]
                    if pid in seen or pid not in roster:
                        raise ValueError(f"문서 ID 중복 또는 명단에 없는 ID: {pid}")
                    person = roster[pid]
                    name = person["name"]
                    if (doc["category"] != person["category"] or
                            doc["is_international"] != (person["region"] == "해외")):
                        raise ValueError(f"인물 분류 불일치: {pid}")
                    body = doc["body"].strip()
                    if not body:
                        raise ValueError(f"빈 본문: {pid}")
                    db.execute("INSERT INTO people VALUES (?, ?, ?, ?, ?)", (
                        pid, name, doc["category"], doc["is_international"], doc["source_url"],
                    ))
                    name_terms = " ".join(tokenize_ko(name))
                    for number, paragraph in enumerate(re.split(r"\n\s*\n", body), start=1):
                        cursor = db.execute(
                            "INSERT INTO passages(person_id, paragraph_number, body) VALUES (?, ?, ?)",
                            (pid, number, paragraph),
                        )
                        rowid = cursor.lastrowid
                        db.execute("INSERT INTO raw_fts(rowid, name, body) VALUES (?, ?, ?)",
                                   (rowid, name, paragraph))
                        db.execute("INSERT INTO kiwi_fts(rowid, name, body) VALUES (?, ?, ?)",
                                   (rowid, name_terms, " ".join(tokenize_ko(paragraph))))
                        passage_count += 1
                    seen.add(pid)
            if missing := roster.keys() - seen:
                raise ValueError(f"문서 누락: {', '.join(sorted(missing))}")
        database.replace(output)
    return len(seen), passage_count


if __name__ == "__main__":
    output = DIRECTORY / "people-bm25.sqlite3"
    people, passages = build_index(
        DIRECTORY / "people-roster.json", DIRECTORY / "wikipedia-people.jsonl", output
    )
    print(f"{people:,}명, {passages:,}개 문단 색인 완료 → {output}")
