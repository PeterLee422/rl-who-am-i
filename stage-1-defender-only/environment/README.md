# Stage 1 게임 환경

LangGraph로 인물 맞히기 한 판을 진행합니다. 질문이나 ID 추측은 각각 시도 1회를 사용합니다. 학습·최종 평가에서는 Attacker가 5회 안에 정답을 맞히면 이기고, 기회를 모두 쓰면 Defender가 이깁니다.

| 파일 | 역할 |
|---|---|
| [state.py](state.py) · [graph.py](graph.py) | 게임 상태, 초기화, 노드 간 전이와 종료 조건 |
| [nodes.py](nodes.py) | 질문·답변·추측 기록, 공개 단서 검색, 시도 차감과 승패 판정 |
| [prompts.py](prompts.py) · [model_game.py](model_game.py) | 역할별 프롬프트 구성과 모델 호출 |

## 사용법

학습과 평가 실행기가 이 환경을 공통으로 호출합니다. Mac에서 한 판을 실행하려면 [기준선 대전 안내](../baseline_test/README.md)를, 모델 없이 게임 규칙을 검사하려면 [환경 테스트 안내](../tests/README.md)를 따릅니다.
