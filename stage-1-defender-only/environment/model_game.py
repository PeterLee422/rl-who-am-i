"""
모델 호출 함수를 Stage 1 게임의 질문·추측, 답변, 검색어 생성에 연결합니다.
"""

import json

from .graph import play
from .prompts import ATTACK, DEFEND, QUERY, attacker_message, defender_message, query_message
from .state import AttackerAction, GameState


def play_model_game(
        person_id,
        facts,
        person_ids,
        max_attempts,
        chat,
        *,
        on_turn=None
    ) -> GameState:
    """
    chat(stage, turn, system, user, schema=None)으로 한 판을 진행한다.
    """
    def action_schema(kind, text_schema):
        return {
            "type": "object",
            "properties": {
                "kind": {
                    "type": "string",
                    "enum": [kind]
                },
                "text": text_schema,
            },
            "required": ["kind", "text"],
            "additionalProperties": False,
        }

    question_schema = action_schema(
        "question",
        {
            "type": "string",
            "minLength": 1
        }
    )
    guess_schema = action_schema(
        "guess",
        {
            "type": "string",
            "enum": person_ids
        }
    )

    def attack(obs):
        attempt = len(obs["history"]) + 1
        message = attacker_message(obs, max_attempts, attempt)
        schema = {"oneOf": [question_schema, guess_schema]} if obs["history"] else question_schema
        action = json.loads(chat("attack", attempt, ATTACK, message, schema))
        
        return AttackerAction(action["kind"], action["text"].strip())

    def defend(obs):
        message = defender_message(obs)
        return chat("defend", len(obs["history"]) + 1, DEFEND, message)

    def write_query(history):
        return chat("query", len(history) + 1, QUERY, query_message(history))

    return play(person_id, facts, max_attempts, attack, defend, query_writer=write_query, on_turn=on_turn)


# Compatibility for callers using the original Ollama entry point.
play_ollama = play_model_game
