"""
공통 파일럿 설정으로 원본 모델이나 저장된 LoRA 어댑터 하나를 평가합니다.
"""

import argparse
import fcntl
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from peft import PeftConfig
from .config import GRPO, parse_pilot_args
from .policy import MODEL, Policy
from .rollout import (
    Episode,
    fingerprint,
    load_people,
    metrics,
    play_episode,
    write_json,
)


def archive_failed_attempt(path):
    """재시도가 중단됐다가 다시 시작돼도 같은 실패 기록은 한 번만 보관한다."""
    directory = path.parent / "failed-attempts"
    directory.mkdir(exist_ok=True)
    attempts = sorted(directory.glob(f"{path.stem}.*.json"))
    if attempts and path.samefile(attempts[-1]):
        return
    archive = directory / f"{path.stem}.{len(attempts) + 1:06d}.json"
    # 평가 잠금으로 재시도를 한 번에 하나씩 실행하고, write_json은 최신 결과 파일을 원자적으로 교체한다.
    archive.hardlink_to(path)


def evaluate(args):
    cards, splits = load_people()
    people = splits[args.split][: args.limit]
    manifest_path = args.output_dir / "evaluation.json"
    previous = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    revision = args.revision
    adapter_hash = None
    if args.adapter:
        config = PeftConfig.from_pretrained(str(args.adapter))
        if config.base_model_name_or_path != MODEL or (revision and config.revision != revision):
            raise ValueError("Adapter and requested base revision do not match.")
        revision = config.revision
        with (args.adapter / "adapter_model.safetensors").open("rb") as f:
            adapter_hash = hashlib.file_digest(f, "sha256").hexdigest()
    policy = Policy(
        revision or previous.get("revision", "main"), args.max_new_tokens,
        adapter=args.adapter, context_length=args.context_length,
    )
    settings = {
        "run_id": args.run_id or "pilot",
        "model": MODEL,
        "revision": policy.revision,
        "adapter_sha256": adapter_hash,
        "seed": args.seed,
        "split": args.split,
        "people": people,
        "max_attempts": args.max_attempts,
        "context_length": args.context_length,
        "repeats": args.repeats,
        "max_new_tokens": args.max_new_tokens,
        "files": fingerprint(),
    }
    if previous and previous != settings:
        raise ValueError("Different evaluation conditions. Use a separate output directory.")
    write_json(manifest_path, settings)
    games = []
    for rep in range(args.repeats):
        for pid in people:
            seed = args.seed + rep
            path = args.output_dir / f"{pid}-seed{seed}.json"
            if path.exists():
                game = Episode(**json.loads(path.read_text()))
                if game.error and args.retry_failed:
                    archive_failed_attempt(path)
                    game = None
            else:
                game = None
            if game is None:
                game = play_episode(policy, cards, pid, seed, max_attempts=args.max_attempts)
                write_json(path, asdict(game))
            games.append(game)
            print(pid, seed, game.error or game.reward, flush=True)
    summary = metrics(games)
    write_json(args.output_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    return int(summary["failed"] > 0)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output-dir", type=Path, help="Override the evaluation records directory")
    cli.add_argument("--adapter", type=Path, help="Saved adapter or Trainer checkpoint directory")
    cli.add_argument("--revision", help="Exact original model revision for a paired comparison")
    cli.add_argument("--split", choices=["validation", "test"])
    cli.add_argument("--limit", type=int)
    cli.add_argument("--repeats", type=int)
    cli.add_argument("--retry-failed", action="store_true")
    args = parse_pilot_args(cli, "evaluation")
    if args.limit is not None and args.limit < 1:
        cli.error("limit must be positive")
    if args.output_dir is None:
        root = GRPO / "records" / (args.run_id or "pilot") / "evaluation"
        if args.split == "test":
            root = root / "test"
        args.output_dir = root / ("after" if args.adapter else "before")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / ".evaluate.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return evaluate(args)


if __name__ == "__main__":
    raise SystemExit(main())
