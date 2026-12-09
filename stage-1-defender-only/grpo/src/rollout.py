"""
기존 Stage-1 게임 그래프를 실행하고 비공개 학습 자료를 공개 대화 이력과 분리해 보관합니다.
"""

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from statistics import mean

from environment import play_model_game
from jsonschema import ValidationError, validate

from .config import DEFAULTS, GRPO
from .policy import Answer, GameOutputError

STAGE = GRPO.parent
SPLITS = STAGE / "data/person_splits.json"
CARDS = STAGE / "data/person_cards.jsonl"


def fingerprint():
    rag = STAGE.parent / "rag-based-test"
    files = [
        CARDS,
        SPLITS,
        rag / "people-bm25.sqlite3",
        rag / "bm25_search.py",
        rag / "bm25_indexing.py",
        GRPO / "requirements.txt",
        *sorted((GRPO / "src").glob("*.py")),
        *sorted((STAGE / "environment").glob("*.py")),
    ]
    result = {}

    for path in files:
        with path.open("rb") as stream:
            result[str(path.relative_to(STAGE.parent))] = hashlib.file_digest(stream, "sha256").hexdigest()
    
    return result


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(path)


def load_people():
    cards = {c["person_id"]: c["facts"] for c in map(json.loads, CARDS.read_text().splitlines())}
    splits = json.loads(SPLITS.read_text())
    ids = [pid for subset in splits.values() for pid in subset]
    
    if len(ids) != len(set(ids)) or set(ids) != set(cards):
        raise ValueError("Each person card must belong to exactly one split.")
    
    return cards, splits


def call_seed(seed, stage, turn, attempt, branch):
    # 첫 질문을 포함해 같은 턴과 시도에서 모든 분기의 질문자가 같은 난수 시드를 사용한다.
    member = branch if stage == "defend" else 0
    key = f"{seed}/{stage}/{turn}/{attempt}/{member}".encode()
    
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big") >> 1


@dataclass
class Episode:
    person_id: str
    seed: int
    branch: int
    calls: list = field(default_factory=list)
    answers: list[Answer] = field(default_factory=list)
    trace: list = field(default_factory=list)
    reward: int | None = None
    error: str | None = None


@dataclass
class TrainingEpisode(Episode):
    turn_rewards: list[float] | None = None
    training_return: float | None = None


def play_episode(
        policy,
        cards,
        person_id,
        seed,
        branch=0,
        *,
        training=False,
        opening=None,
        max_attempts=DEFAULTS["game"]["max_attempts"],
    ):
    episode_type = TrainingEpisode if training else Episode
    episode = episode_type(person_id, seed, branch)

    def chat(stage, turn, system, user, schema=None):
        first = opening is not None and stage == "attack" and turn == 1
        if first and "question" in opening:
            episode.calls.append(
                {
                    **opening["question"],
                    "reused": True,
                    "generated_tokens": 0,
                    "elapsed_s": 0.0,
                }
            )
            return opening["question"]["content"]
        
        for attempt in range(1, 4):
            sampled_seed = call_seed(seed, stage, turn, attempt, branch)
            start = time.perf_counter()
            try:
                generation = policy.generate(
                    stage, system, user, sampled_seed,
                    record_answer=training and stage == "defend",
                )
            except GameOutputError as exc:
                # 프롬프트 자체가 문맥 길이 한도를 넘어 시드를 바꿔도 생성할 수 없다.
                episode.calls.append({
                    "stage": stage,
                    "turn": turn,
                    "attempt": attempt,
                    "seed": sampled_seed,
                    "content": "",
                    "reasoning_content": "",
                    "generated_tokens": 0,
                    "elapsed_s": time.perf_counter() - start,
                    "error": str(exc),
                })
                raise
            public, error = generation.content, generation.error
            if not error and schema:
                try:
                    action = json.loads(public)
                    validate(action, schema)
                    if not action["text"].strip():
                        raise ValueError("Empty action text.")
                    
                except (ValueError, ValidationError) as exc:
                    error = (
                        f"Invalid Attacker action: {exc.message if isinstance(exc, ValidationError) else exc}"
                    )

            episode.calls.append(
                {
                    "stage": stage,
                    "turn": turn,
                    "attempt": attempt,
                    "seed": sampled_seed,
                    "content": public,
                    "reasoning_content": generation.reasoning_content,
                    "generated_tokens": generation.generated_tokens,
                    "elapsed_s": time.perf_counter() - start,
                    "error": error,
                }
            )
            if not error:
                if first:
                    opening["question"] = episode.calls[-1]

                if generation.answer is not None:
                    episode.answers.append(generation.answer)

                return public
            
        raise GameOutputError(f"{stage}, turn {turn}: {error}")

    try:
        game = play_model_game(
            person_id,
            cards[person_id],
            sorted(cards),
            max_attempts, chat,
            on_turn=episode.trace.append,
        )
    except GameOutputError as exc:
        episode.error = str(exc)
    else:
        episode.reward = game["reward"]

    return episode


def metrics(games):
    completed = [game for game in games if game.reward is not None]
    result = {
        "games": len(games),
        "completed": len(completed),
        "failed": len(games) - len(completed),
        "completion_rate": len(completed) / len(games),
        "generated_tokens": sum(c["generated_tokens"] for g in games for c in g.calls),
        "generation_seconds": sum(c["elapsed_s"] for g in games for c in g.calls),
    }

    if completed:
        result["mean_reward"] = mean(g.reward for g in completed)
        result["defender_win_rate"] = mean(g.reward == 1 for g in completed)
        result["mean_attempts"] = mean(len(g.trace) for g in completed)
        
    return result


def save_games(path, games, summary):
    write_json(
        path,
        {
            "metrics": summary,
            "games": [asdict(g) for g in games]
        }
    )
