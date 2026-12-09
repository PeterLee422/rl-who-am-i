# Mac에서 기준선 대전 실행하기

Mac 호스트의 Ollama가 Apple GPU에서 모델을 실행하고 Docker가 게임과 검색을 담당합니다. Docker Desktop과 Ollama를 실행합니다. `rag-based-test/people-bm25.sqlite3`가 없으면 [색인 생성 안내](../../rag-based-test/README.md)를 따릅니다.

## 사용법

저장소 루트에서 아래 명령을 실행하면 원본 모델로 세종대왕 한 판을 진행합니다.

```sh
cd stage-1-defender-only/baseline_test
ollama pull qwen3.5:9b
docker compose run --rm baseline --target-ids person-001
```

같은 디렉터리에서 실행할 범위를 선택할 수 있습니다.

| 명령 | 실행 범위 |
|---|---|
| `docker compose run --rm baseline --per-category 1` | 5개 분야에서 1명씩, 총 5판 |
| `docker compose run --rm baseline` | 분야별 20명, 총 100판 |

[Compose 설정](compose.yaml)은 판당 최대 5턴, 스트리밍, 모델 전체 GPU 적재 검사를 적용합니다. GPU 검사에서 중단되면 Mac 터미널에서 `ollama ps`의 `PROCESSOR`가 `100% GPU`인지 확인합니다.

결과는 `../baseline-results-mac/metal/<실험조건ID>/`에 판별 JSON으로 저장됩니다. `trace`에는 공개 대화와 승패, `calls`에는 호출별 추론·공개 출력이 담깁니다. 실패한 판은 같은 명령에 `--retry-failed`를 붙여 재시도합니다.
