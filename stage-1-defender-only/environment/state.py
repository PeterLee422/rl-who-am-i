"""
LangGraph States
"""

from dataclasses import dataclass
from typing import Literal, TypedDict


@dataclass(frozen=True)
class AttackerAction:
    # Attacker는 매 턴 질문과 추측 중 하나를 선택할 수 있습니다.
    kind: Literal["question", "guess"]
    text: str


class GameState(TypedDict):
    target_id: str          # 정답 인물 ID
    target_name: str        # 정답 인물 이름
    facts: tuple[str, ...]  # 정답 인물의 사실 카드 (Defender가 답변에 참고할 문장들)
    remaining: int          # Attacker에게 남은 행동 횟수 (1씩 감소)
    history: list[dict]     # 완료된 행동 history
    attacker_action: AttackerAction | None  # Attacker가 최근에 제출한 Action
    answer: str             # 현재 질문에 대하여 Defender가 생성한 답변
    query: str              # 가장 최근에 생성된 Query(for retrieval)
    ranked_candidates: list[dict]  # 최신 질의의 BM25 순위. 오답을 대체할 후순위 후보 포함
    candidates: list[dict]  # 현재 행동을 선택할 때 Attacker에게 표시한 최대 5명
    search_query: str | None# Attacker Action 직전에 새로 실행한 query를 남기기 위한 임시값
    trace: list[dict]       # 실험 분석용 기록
    terminate_reason: str         # 정답: correct_guess, 시도 소진: attempts_exhausted
    reward: int             # Defender 기준 rewrad (정답: -1, 시도 소진: +1)
