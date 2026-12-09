"""
Stage 1 한 판을 실행합니다.
- Ollama 사용
"""

import argparse
import json
import sys
from contextlib import closing
from pathlib import Path

from langchain_ollama import ChatOllama

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from environment import play_model_game
from environment.graph import open_index


def load_person_facts(person_id: str) -> tuple[str, ...]:
    path = Path(__file__).resolve().parents[1] / "data" / "person_cards.jsonl"
    with path.open(encoding="utf-8") as cards:
        for line in cards:
            card = json.loads(line)
            if card["person_id"] == person_id:
                facts = card["facts"]
                if not isinstance(facts, list) or not facts or not all(isinstance(f, str) and f.strip() for f in facts):
                    raise ValueError(f"{person_id} 카드의 facts에는 비어 있지 않은 사실 문장이 필요합니다.")
                
                return tuple(facts)
            
    raise ValueError(f"{path.name}에 {person_id} 카드가 없습니다.")


def run_game(args):
    settings = dict(
        base_url=args.base_url,
        temperature=1,
        num_predict=8192,
        num_ctx=args.num_ctx,
        client_kwargs={"timeout": 180}
    )
    defender_reasoning = args.defender_reasoning if args.defender_reasoning is not None else args.reasoning
    attacker = ChatOllama(model=args.attacker_model, reasoning=args.reasoning, **settings)
    defender = ChatOllama(model=args.defender_model, reasoning=defender_reasoning, **settings)

    reasoning_by_turn = {}

    def reply(stage, turn, prompt, observation, schema=None):
        if stage == "defend":
            model, reasoning_enabled = defender, defender_reasoning
        else:
            model, reasoning_enabled = attacker, args.reasoning
        if schema is not None:
            model = model.bind(format=schema)

        messages = [("system", prompt), ("human", observation)]
        for attempt in (1, 2, 3):
            response = model.invoke(messages)
            content = response.content if isinstance(response.content, str) else ""
            reasoning = response.additional_kwargs.get("reasoning_content") or ""

            if reasoning_enabled is not False:
                # 일부 모델은 추론을 별도 필드 대신 본문의 닫는 태그 앞에 반환한다.
                inline, closing_tag, final = content.partition("</think>")
                if closing_tag:
                    reasoning = reasoning or inline.strip().removeprefix("<think>").strip()
                    content = final
                elif content.lstrip().startswith("<think>"):
                    reasoning = reasoning or content.lstrip().removeprefix("<think>").strip()
                    content = ""
                if reasoning or reasoning_enabled:
                    reasoning_by_turn.setdefault(turn, {})[stage] = reasoning or None

            if content.strip():
                return content.strip()
            
            meta = response.response_metadata
            detail = (
                f"{stage}({turn}번째 시도, 호출 {attempt})에서 최종 답변이 비었습니다. "
                f"model={meta.get('model')}, done_reason={meta.get('done_reason')}, "
                f"prompt_eval_count={meta.get('prompt_eval_count')}, "
                f"eval_count={meta.get('eval_count')}, reasoning_chars={len(reasoning)}"
            )
            if attempt == 3:
                raise ValueError(detail)
            
            print(detail + " 같은 설정으로 재시도합니다.", file=sys.stderr)

    with closing(open_index()) as db:
        person_ids = [row[0] for row in db.execute("SELECT person_id FROM people ORDER BY person_id")]

    game = play_model_game(args.target_id, load_person_facts(args.target_id), person_ids, args.max_attempts, reply)

    for turn, reasoning in reasoning_by_turn.items():
        game["trace"][turn - 1]["reasoning_content"] = reasoning

    return {
        "attacker_model": args.attacker_model,
        "defender_model": args.defender_model,
        "reasoning": args.reasoning if args.reasoning == defender_reasoning else None,
        "attacker_reasoning": args.reasoning,
        "defender_reasoning": defender_reasoning,
        "max_attempts": args.max_attempts,
        **{key: game[key] for key in ("target_id", "target_name", "trace", "terminate_reason", "reward")}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attacker-model", default="qwen3:1.7b-q8_0")
    parser.add_argument("--defender-model", default="exaone-4.0-1.2b")
    parser.add_argument("--base-url", default="http://127.0.0.1:11434")
    parser.add_argument("--target-id", default="person-001", help="정답 인물 카드 ID (기본값: 세종대왕)")
    parser.add_argument("--max-attempts", type=int, default=4)
    parser.add_argument("--num-ctx", type=int, default=8192, help="입력과 생성을 합친 컨텍스트 크기")
    parser.add_argument("--reasoning", action=argparse.BooleanOptionalAction, default=None,
                        help="양쪽 모델의 thinking 모드 (생략하면 모델 기본값)")
    parser.add_argument("--defender-reasoning", action=argparse.BooleanOptionalAction, default=None,
                        help="Defender 답변에만 적용할 thinking 모드 (생략하면 공통 설정 사용)")
    args = parser.parse_args()

    try:
        result = run_game(args)
    except Exception as error:
        parser.exit(1, f"모델 대전 실행 실패 ({type(error).__name__}): {error}\n")

    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
