"""
LangGraph Graph 조립 지점
"""

import sqlite3
import sys
from collections.abc import Callable
from contextlib import closing
from functools import partial
from pathlib import Path

from langgraph.graph import END, START, StateGraph

from .nodes import attack, defend, generate_query, record, retrieve
from .state import AttackerAction, GameState

# BM25 based RAG module
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "rag-based-test"))
from bm25_search import open_index, search


def build_graph(db: sqlite3.Connection, attacker: Callable[[dict], AttackerAction],
                defender: Callable[[dict], str], *, query_writer: Callable[[list[dict]], str],
                on_turn: Callable[[dict], None] | None = None):
    """
    그래프 조립하기
    """

    graph = StateGraph(GameState)
    graph.add_node("attacker", partial(attack, db=db, attacker=attacker))
    graph.add_node("defender", partial(defend, defender=defender))
    graph.add_node("generate_query", partial(generate_query, query_writer=query_writer))

    def search_people(query, limit):
        return search(db, query, index="kiwi", limit=limit)

    graph.add_node("retrieve", partial(retrieve, search_people=search_people))
    graph.add_node("record", partial(record, on_turn=on_turn))

    graph.add_edge(START, "attacker")
    graph.add_conditional_edges(
        "attacker",
        lambda s: s["attacker_action"].kind,
        {"question": "defender", "guess": "record"}
    )
    graph.add_edge("generate_query", "retrieve")
    graph.add_edge("retrieve", "attacker")
    graph.add_edge("defender", "record")

    def after_record(state: GameState):
        if state["terminate_reason"]:
            return END
        if state["attacker_action"].kind == "question":
            return "generate_query"
        return "attacker"

    graph.add_conditional_edges("record", after_record, [END, "generate_query", "attacker"])
    
    return graph.compile()


def play(
        target_id: str,
        facts: tuple[str, ...],
        max_attempts: int,
        attacker: Callable[[dict], AttackerAction],
        defender: Callable[[dict], str],
        *, query_writer: Callable[[list[dict]], str], on_turn: Callable[[dict], None] | None = None
    ) -> GameState:
    """
    새 게임을 시작하고 종료 후 분석용 상태를 반환
    - 추측은 인물 ID로 제출합니다.
    """
    if max_attempts < 1:
        raise ValueError("허용 시도는 1회 이상이어야 합니다.")

    with closing(open_index()) as db:
        target = db.execute("SELECT name FROM people WHERE person_id = ?", (target_id,)).fetchone()
        if target is None:
            raise ValueError("색인에 없는 정답 인물입니다.")

        initial = GameState(
            target_id=target_id,
            target_name=target[0],
            facts=facts,
            remaining=max_attempts,
            history=[],
            attacker_action=None,
            answer="",
            query="",
            ranked_candidates=[],
            candidates=[],
            search_query=None,
            trace=[],
            terminate_reason="",
            reward=0
        )

        graph = build_graph(
            db, attacker, defender, query_writer=query_writer, on_turn=on_turn
        )
        return graph.invoke(initial, {"recursion_limit": max_attempts * 5 + 2})
