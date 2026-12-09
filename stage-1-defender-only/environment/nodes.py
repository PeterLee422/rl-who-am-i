"""
LangGraph Nodes
"""

import sqlite3
from collections.abc import Callable
from copy import deepcopy

from .state import AttackerAction, GameState


DISPLAY_LIMIT = 5


def attack(
        state: GameState,
        *,
        db: sqlite3.Connection,
        attacker: Callable[[dict], AttackerAction]
    ):
    """
    History와 최신 candidate를 기준으로 다음 행동을 결정한다.
    - 추가 질문하기 or 인물 추측하기
    """
    # 진행 중인 게임의 이전 guess는 모두 오답이다. 정답이면 그 턴에서 종료한다.
    wrong_ids = {turn["text"] for turn in state["history"] if turn["kind"] == "guess"}
    ranked = state.get("ranked_candidates", state["candidates"])
    candidates = [person for person in ranked if person["person_id"] not in wrong_ids][:DISPLAY_LIMIT]
    action = attacker(deepcopy({
        "remaining": state["remaining"],
        "history": state["history"],
        "candidates": candidates,
    }))

    if action.kind not in ("question", "guess") or not action.text.strip():
        raise ValueError("질문이나 인물 ID 추측을 제출해야 합니다.")

    if not state["history"] and action.kind != "question":
        raise ValueError("첫 시도에는 질문이 필요합니다.")

    if action.kind == "guess" and not db.execute(
        "SELECT 1 FROM people WHERE person_id = ?", (action.text,)
    ).fetchone():
        raise ValueError("추측에는 색인에 있는 인물 ID가 필요합니다.")

    return {
        "attacker_action": action,
        "candidates": candidates,
        "remaining": state["remaining"] - 1,
        "answer": "",
    }


def generate_query(state: GameState, *, query_writer: Callable[[list[dict]], str]):
    """
    최신 답변까지 포함한 history로 Attacker의 검색 질의를 작성한다.
    """
    query = query_writer(deepcopy(state["history"]))
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Attacker의 검색 질의는 비어 있지 않은 문자열이어야 합니다.")
    
    return {"query": query.strip(), "search_query": query.strip()}


def retrieve(state: GameState, *, search_people: Callable[[str, int], list[dict]]):
    """
    추측이 연속돼도 재검색 없이 후보를 보충할 만큼 이번 질의의 순위를 보관한다.
    """
    max_attempts = len(state["history"]) + state["remaining"]
    ranked = search_people(state["query"], DISPLAY_LIMIT + max_attempts)
    
    return {"ranked_candidates": ranked}


def defend(
        state: GameState,
        *, defender: Callable[[dict], str]
    ):
    """
    
    """
    question = state["attacker_action"].text
    answer = defender({
        "target_id": state["target_id"],
        "target_name": state["target_name"],
        "facts": state["facts"],
        "question": question,
        "history": deepcopy(state["history"]),
        "remaining": state["remaining"],
    })

    if not answer.strip():
        raise ValueError("빈 Defender 답변입니다.")

    return {"answer": answer}


def record(
        state: GameState, *, on_turn=None
    ):
    action = state["attacker_action"]
    turn = {"kind": action.kind, "text": action.text}
    reason = ""

    if action.kind == "question":
        turn["answer"] = state["answer"]
    else:
        turn["guess_correct"] = action.text == state["target_id"]
        if turn["guess_correct"]:
            reason = "correct_guess"

    if not reason and state["remaining"] == 0:
        reason = "attempts_exhausted"

    reward = {"": 0, "correct_guess": -1, "attempts_exhausted": 1}[reason]
    log = dict(
        turn,
        remaining=state["remaining"],
        query=state["query"],
        search_query=state["search_query"],
        candidate_ids=[c["person_id"] for c in state["candidates"]],
        candidate_name=[c["name"] for c in state["candidates"]],
        terminate_reason=reason,
        reward=reward
        )

    if on_turn is not None:
        on_turn(deepcopy(log))

    return {
        "history": [*state["history"], turn],
        "trace": [*state["trace"], log],
        "search_query": None,
        "reward": reward, "terminate_reason": reason
    }
