"""
Ollama와 environment/를 사용해 Stage 1 baseline 대결을 반복합니다.

프로젝트 루트에서 실행 (Ollama 서버와 모델이 준비된 상태):
    uv run --locked --extra rag --extra environment-test stage-1-defender-only/baseline_test/run_baseline.py
기본 조건: Qwen3.5 9B 양쪽 추론 활성화, 5개 카테고리에서 20명씩, 인물당 1판, 공통 시드 42.
"""

import argparse
import fcntl
import hashlib
import json
import sys
import time
from collections import Counter
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from functools import partial
from importlib.metadata import version
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from uuid import uuid4

DIRECTORY = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(DIRECTORY))

from environment import play_model_game
from environment.graph import open_index

RAG = DIRECTORY.parent / "rag-based-test"
CARDS = DIRECTORY / "data/person_cards.jsonl"
OLLAMA_TIMEOUT_S = 600


def select_category_targets(db, per_category):
    """
    인물 ID 해시 순서로 카테고리별 고정 표본을 뽑는다.
    """
    if type(per_category) is not int or per_category < 1:
        raise ValueError("카테고리별 인원수는 1 이상의 정수여야 합니다.")
    
    groups = {}
    for category, pid in db.execute("SELECT category, person_id FROM people ORDER BY category, person_id"):
        groups.setdefault(category, []).append(pid)

    targets = []
    for category, ids in groups.items():
        if per_category > len(ids):
            raise ValueError(f"{category}: {len(ids)}명 중 {per_category}명을 뽑을 수 없습니다.")
        
        ids.sort(key=lambda pid: hashlib.sha256(pid.encode("utf-8")).digest())
        targets.extend(ids[:per_category])
        
    return targets


@contextmanager
def open_api_response(base_url, endpoint, payload=None, timeout=OLLAMA_TIMEOUT_S):
    data = json.dumps(payload).encode() if payload is not None else None
    request = Request(base_url.rstrip("/") + endpoint, data, {"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=timeout) as response:
            yield response
        
    except HTTPError as error:
        detail = error.read(1000).decode(errors="replace")
        raise RuntimeError(f"Ollama {endpoint} HTTP {error.code}: {detail}") from error
    
    except URLError as error:
        raise RuntimeError(f"Ollama 연결 실패 ({request.full_url}): {error.reason}") from error


def api(base_url, endpoint, payload=None, timeout=OLLAMA_TIMEOUT_S):
    with open_api_response(base_url, endpoint, payload, timeout) as response:
        return json.load(response)


def stream_chat(base_url, payload, call, start):
    """
    Read Ollama NDJSON through its terminal frame; keep partial input for diagnosis.
    """
    progress = {
        "chunks": 0,
        "first_chunk_s": None,
        "last_chunk_s": None,
        "done": False
    }
    call["stream"] = progress
    raw = {}
    content = []
    thinking = []
    try:
        with open_api_response(base_url, "/api/chat", payload) as response:
            for line in response:
                if not line.strip():
                    continue

                elapsed = round(time.monotonic() - start, 3)
                if progress["chunks"] == 0:
                    progress["first_chunk_s"] = elapsed

                progress["last_chunk_s"] = elapsed
                progress["chunks"] += 1

                frame = json.loads(line)
                if "error" in frame:
                    raise RuntimeError(f"Ollama stream: {frame['error']}")
                
                message = frame.get("message", {})
                content.append(message.get("content") or "")
                thinking.append(message.get("thinking") or "")
                raw.update({k: v for k, v in message.items() if k not in ("content", "thinking")})
                
                if frame.get("done") is True:
                    progress["done"] = True
                    break
            else:
                raise EOFError("Ollama stream ended before done=true.")
    finally:
        raw["content"] = "".join(content)
        if any(thinking):
            raw["thinking"] = "".join(thinking)

        call["raw_message"] = raw

    return {**frame, "message": raw}


def save(path, record):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def require_full_gpu(base_url, model, generation):
    # Use the game's context size even when warming a model after a role switch.
    api(base_url, "/api/chat", {
        "model": model,
        "messages": [],
        "stream": False,
        "options": generation,
        "keep_alive": "10m",
    })
    models = api(base_url, "/api/ps")["models"]
    loaded = next((item for item in models if item.get("name") == model), {})
    size = loaded.get("size")
    if not isinstance(size, int) or size <= 0 or loaded.get("size_vram") != size:
        raise RuntimeError(
            f"{model}: GPU 전체 적재를 확인할 수 없습니다 "
            f"(size_vram={loaded.get('size_vram')}, size={size}). "
            "호스트에서 ollama ps의 PROCESSOR와 사용 가능한 GPU 메모리를 확인하세요."
        )


def chat(
        stage,
        turn,
        system,
        user,
        schema=None,
        *,
        args,
        record,
        path
    ):
    model = args.defender_model if stage == "defend" else args.attacker_model
    payload = {
        "model": model,
        "stream": args.stream,
        "think": args.reasoning,
        "keep_alive": "10m",
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "options": {
            **record["settings"]["generation"],
            "seed": record["seed"]
        },
    }
    if schema is not None:
        payload["format"] = schema
    for attempt in (1, 2, 3):
        if args.require_full_gpu:
            try:
                require_full_gpu(args.base_url, model, record["settings"]["generation"])
            except (RuntimeError, OSError, ValueError, KeyError) as error:
                raise SystemExit(f"GPU 확인 실패로 대전을 중단합니다. {error}") from error
        
        call = {
            "stage": stage,
            "turn": turn,
            "attempt": attempt,
            "seed": record["seed"],
            "model": model,
            "think": args.reasoning,
        }
        record["calls"].append(call)
        start = time.monotonic()
        try:
            if args.stream:
                data = stream_chat(args.base_url, payload, call, start)
            else:
                data = api(args.base_url, "/api/chat", payload)

            message = data["message"]
            call["raw_message"] = message.copy()
            content = (message.get("content") or "").strip()
            thinking = (message.get("thinking") or "").strip()
            inline, end_tag, final = content.partition("</think>")
            
            if end_tag:
                thinking = thinking or inline.removeprefix("<think>").strip()
                content = final.strip()
            elif content.startswith("<think>"):
                thinking = thinking or content.removeprefix("<think>").strip()
                content = ""

            call.update(
                content=content,
                reasoning_content=thinking or None,
                prompt_tokens=data.get("prompt_eval_count"),
                generated_tokens=data.get("eval_count"),
                done_reason=data.get("done_reason"),
            )
            if not content:
                continue

            if data.get("done_reason") == "length":
                raise ValueError(f"{stage} {turn}회: 최종 출력이 토큰 한도에서 잘렸습니다.")
            
            return content
        
        finally:
            call["elapsed_s"] = round(time.monotonic() - start, 3)
            save(path, record)

    raise ValueError(f"{stage} {turn}회: 세 번 모두 최종 출력이 비었습니다.")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def experiment_settings(args):
    installed = {m["name"]: m for m in api(args.base_url, "/api/tags")["models"]}
    models = {}
    for role, name in (("attacker", args.attacker_model), ("defender", args.defender_model)):
        if name not in installed:
            raise ValueError(f"Ollama에 {name} 모델이 필요합니다. ollama pull {name}")
        
        model = installed[name]
        models[role] = {
            "name": name,
            "digest": model["digest"],
            "quantization": model["details"]["quantization_level"]
        }
    sources = [
        Path(__file__).resolve(),
        *sorted((DIRECTORY / "environment").glob("*.py")),
        RAG / "bm25_search.py",
        RAG / "bm25_indexing.py"
    ]

    return {
        "models": models,
        "ollama_version": api(args.base_url, "/api/version")["version"],
        "require_full_gpu": args.require_full_gpu,
        "stream": args.stream,
        "socket_timeout_s": OLLAMA_TIMEOUT_S,
        "langgraph": version("langgraph"),
        "kiwipiepy": version("kiwipiepy"),
        "reasoning": args.reasoning,
        "base_seed": args.base_seed,
        "max_attempts": args.max_attempts,
        "generation": {
            "num_ctx": 32768,
            "num_predict": 16384,
            "temperature": 1.0
        },
        "cards_sha256": digest(CARDS),
        "db_sha256": digest(RAG / "people-bm25.sqlite3"),
        "source_sha256": {p.name: digest(p) for p in sources},
    }


def run_batch(args, settings, directory, people, facts):
    outcomes = Counter()
    person_ids = sorted(people)
    total = len(args.target_ids) * args.repeats

    for rep in range(1, args.repeats + 1):
        for person_id in args.target_ids:
            game_id = f"{person_id}-r{rep:03d}"
            latest = max(directory.glob(f"{game_id}.*.json"), default=None)
            if latest:
                previous = json.loads(latest.read_text(encoding="utf-8"))
                if previous["status"] == "completed":
                    outcomes[previous["terminate_reason"]] += 1
                    continue

                if previous["status"] == "failed" and not args.retry_failed:
                    outcomes["failed"] += 1
                    continue

            now = datetime.now(UTC)
            path = directory / f"{game_id}.{now:%Y%m%dT%H%M%S%fZ}.{uuid4().hex[:8]}.json"
            record = {
                "game_id": game_id,
                "status": "started",
                "started_at": now.isoformat(),
                "target_id": person_id,
                "target_name": people[person_id],
                "seed": args.base_seed + rep - 1,
                "settings": settings,
                "trace": [],
                "calls": [],
            }
            save(path, record)
            print(f"[{sum(outcomes.values()) + 1}/{total}] {game_id} {people[person_id]}", flush=True)
            start = time.monotonic()
            try:
                reply = partial(
                    chat,
                    args=args,
                    record=record,
                    path=path
                )
                game = play_model_game(
                    person_id,
                    tuple(facts[person_id]),
                    person_ids,
                    args.max_attempts,
                    reply,
                    on_turn=record["trace"].append,
                )
            except Exception as error:  # noqa: BLE001 -- preserve failed episodes and continue the batch.
                record.update(
                    status="failed",
                    error={
                        "type": type(error).__name__,
                        "message": str(error)
                    }
                )
                print(f"  실패: {error}", flush=True)
                outcomes["failed"] += 1
            else:
                record.update(
                    status="completed",
                    trace=game["trace"],
                    reward=game["reward"],
                    terminate_reason=game["terminate_reason"]
                )
                outcomes[game["terminate_reason"]] += 1
                print(f"  {game['terminate_reason']}", flush=True)

            record["finished_at"] = datetime.now(UTC).isoformat()
            record["elapsed_s"] = round(time.monotonic() - start, 2)
            save(path, record)

    attacker = outcomes["correct_guess"]
    defender = outcomes["attempts_exhausted"]
    completed = attacker + defender
    print(f"완료 {completed}/{total} · 실패 {outcomes['failed']}판")
    if completed:
        print(f"Attacker 승률 {attacker}/{completed} ({attacker/completed:.1%})")
        print(f"Defender 승률 {defender}/{completed} ({defender/completed:.1%})")
    
    return int(completed != total)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--attacker-model", default="qwen3.5:9b")
    parser.add_argument("--defender-model", default="qwen3.5:9b")
    parser.add_argument("--base-url", default="http://127.0.0.1:11434")
    parser.add_argument("--stream", action="store_true", help="게임 생성 응답을 Ollama 스트림으로 수신")
    parser.add_argument("--require-full-gpu", action="store_true", help="모델이 GPU에 전부 적재된 경우에만 생성")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--per-category", type=int, default=20, help="카테고리별 인물 수 (기본 20명)")
    selection.add_argument("--target-ids", nargs="+", help="직접 지정한 인물만 실행")
    parser.add_argument("--repeats", type=int, default=1, help="인물당 게임 수 (기본 1판)")
    parser.add_argument("--base-seed", type=int, default=42)
    parser.add_argument("--max-attempts", type=int, default=8)
    parser.add_argument("--reasoning", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--output-dir", type=Path, default=DIRECTORY / "baseline-results")
    parser.add_argument("--retry-failed", action="store_true", help="실패한 게임도 다시 실행")
    args = parser.parse_args()

    if args.repeats < 1 or args.max_attempts < 1:
        parser.error("반복 수와 시도 상한은 양수여야 합니다.")

    with closing(open_index()) as db:
        people = dict(db.execute("SELECT person_id, name FROM people ORDER BY person_id"))
        if args.target_ids is None:
            try:
                args.target_ids = select_category_targets(db, args.per_category)
            except ValueError as error:
                parser.error(str(error))

    if len(set(args.target_ids)) != len(args.target_ids):
        parser.error("--target-ids에 중복 인물이 있습니다.")

    with CARDS.open(encoding="utf-8") as stream:
        cards = (json.loads(line) for line in stream)
        facts = {card["person_id"]: card["facts"] for card in cards}

    for pid in args.target_ids:
        items = facts.get(pid)
        if pid not in people or not isinstance(items, list) or not items:
            parser.error(f"{pid}: 색인 또는 사실 카드가 없습니다.")
            
        if not all(isinstance(item, str) and item.strip() for item in items):
            parser.error(f"{pid}: 사실 카드에 잘못된 문장이 있습니다.")

    settings = experiment_settings(args)
    key = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:16]
    directory = args.output_dir / key
    directory.mkdir(parents=True, exist_ok=True)
    print(f"결과 폴더: {directory}", flush=True)
    with (directory / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, "같은 결과 폴더에서 이미 실험이 진행 중입니다.\n")
        
        return run_batch(
            args,
            settings,
            directory,
            people,
            facts
        )


if __name__ == "__main__":
    raise SystemExit(main())
