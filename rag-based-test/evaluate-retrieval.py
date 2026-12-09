"""
파일럿 인물의 단서로 원문 index와 형태소 index의 검색 성능을 비교합니다.
"""

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from bm25_indexing import DIRECTORY
from bm25_search import INDEX_TABLES, open_index, search


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def evaluate(db: sqlite3.Connection) -> dict:
    pilot = read_jsonl(DIRECTORY.parent / "keyword-knowledge" / "pilot-person-candidates.jsonl")
    clues = read_jsonl(DIRECTORY / "pilot-retrieval-clues.jsonl")
    names = {person["id"]: person["name"] for person in pilot}

    if len(clues) != 60 or len(names) != 60 or {row["person_id"] for row in clues} != names.keys():
        raise ValueError("파일럿 60명의 인물 ID와 단서가 일대일로 대응해야 합니다.")
    
    indexed = dict(db.execute("SELECT person_id, name FROM people"))
    if len(indexed) != 500 or any(indexed.get(pid) != name for pid, name in names.items()):
        raise ValueError("파일럿 인물 전원을 포함하는 500명 색인이 필요합니다.")

    results = []
    for row in clues:
        pid, clue = row["person_id"], row["clue"]

        if not clue.strip() or names[pid] in clue:
            raise ValueError(f"단서가 비었거나 정답 이름이 포함되었습니다: {pid}")
        rankings = {}

        for index in INDEX_TABLES:
            candidates = search(db, clue, index, limit=5)
            rank = next((i for i, c in enumerate(candidates, 1) if c["person_id"] == pid), None)
            rankings[index] = {"target_rank": rank, "candidates": candidates}

        results.append({"person_id": pid, "name": names[pid], "clue": clue, "rankings": rankings})

    summary = {}
    for index in INDEX_TABLES:
        ranks = [result["rankings"][index]["target_rank"] for result in results]
        top1 = ranks.count(1)
        top5 = len(ranks) - ranks.count(None)
        summary[index] = {"top1_hits": top1, "top1_accuracy": top1 / len(ranks),
                          "top5_hits": top5, "recall_at_5": top5 / len(ranks)}
    
    return {"candidate_count": len(indexed), "clue_count": len(clues),
            "summary": summary, "results": results}


if __name__ == "__main__":
    with closing(open_index()) as db:
        report = evaluate(db)
    output = DIRECTORY / "pilot-retrieval-results.json"
    with TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / output.name
        staged.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        staged.replace(output)
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    print(output)
