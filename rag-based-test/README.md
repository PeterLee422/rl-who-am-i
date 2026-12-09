# 한국어 인물 검색 색인

게임의 질문자(Attacker)는 공개 대화로 만든 검색어로 인물 500명을 검색합니다. SQLite FTS5의 BM25 점수로 위키백과 문단을 정렬하고, 서로 다른 인물 최대 5명의 이름·ID·근거 문단을 반환합니다. 입력은 [인물 명단](people-roster.json)과 [위키백과 문서](wikipedia-people.jsonl)입니다.

## 사용법

저장소 루트에서 실행합니다. `uv`, Python 3.12 이상, FTS5를 지원하는 SQLite가 필요합니다.

```sh
# 색인 파일이 없을 때 생성
uv run --locked --extra rag rag-based-test/bm25_indexing.py

# 단서 하나로 검색
uv run --locked --extra rag rag-based-test/bm25_search.py "훈민정음을 창제한 왕이다" --index kiwi

# 고정 단서 60개로 원문 색인과 Kiwi 형태소 색인 비교
uv run --locked --extra rag rag-based-test/evaluate-retrieval.py
```

색인은 `people-bm25.sqlite3`에, 평가 결과는 [pilot-retrieval-results.json](pilot-retrieval-results.json)에 저장됩니다. 고정 단서 60개에서 정답이 상위 5명에 든 횟수는 원문 색인 50회, 게임에 사용한 Kiwi 색인 58회였습니다.
