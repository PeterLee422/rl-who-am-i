"""
A100 파일럿에서는 TRL 최적화 스텝마다 현재 정책으로 한 그룹의 대전을 수집합니다.
"""

import argparse
import fcntl
import json
import os
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

import torch
import wandb
from datasets import Dataset
from transformers import set_seed
from trl import GRPOConfig

from .config import GRPO, parse_pilot_args
from .policy import MODEL, Policy
from .reward import training_returns
from .rollout import fingerprint, load_people, write_json
from .trainer import GameTrainer, UpdateAudit


@contextmanager
def run_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def archive_uncheckpointed_groups(directory, checkpoint_step):
    """
    중단된 학습의 그룹을 다시 실행하기 전에 기존 대전 기록을 보관합니다.
    """
    archive = directory / "superseded" / uuid4().hex
    for path in sorted(directory.glob("group-*.json")):
        if int(path.stem.removeprefix("group-")) > checkpoint_step:
            archive.mkdir(parents=True, exist_ok=True)
            path.rename(archive / path.name)


def train(args):
    root = args.output_dir
    manifest_path = root / "run.json"
    previous = json.loads(manifest_path.read_text()) if args.resume and manifest_path.exists() else None
    
    if args.resume and previous is None:
        raise ValueError("No run.json to resume.")
    
    if not args.resume and any(p.name != ".train.lock" for p in root.iterdir()):
        raise ValueError("Choose a new output directory or use --resume.")
    
    if not args.resume and any(p.name != ".train.lock" for p in args.records_dir.iterdir()):
        raise ValueError("Training records already exist. Use a different run ID.")
    
    set_seed(args.seed)
    revision = args.revision or (previous["revision"] if previous else "main")
    policy = Policy(
        revision,
        args.max_new_tokens,
        rank=args.rank,
        context_length=args.context_length,
        lora_alpha_multiplier=args.lora_alpha_multiplier,
        target_modules=args.target_modules,
    )
    cards, splits = load_people()
    
    manifest = {
        "run_id": args.run_id,
        "records_dir": os.path.relpath(args.records_dir, root),
        "model": MODEL,
        "revision": policy.revision,
        "rank": args.rank,
        "learning_rate": args.learning_rate,
        "group_size": args.group_size,
        "turn_bonus": args.turn_bonus,
        "max_steps": args.steps,
        "save_steps": args.save_steps,
        "max_new_tokens": args.max_new_tokens,
        "seed": args.seed,
        "max_attempts": args.max_attempts,
        "context_length": args.context_length,
        "lora_alpha": args.rank * args.lora_alpha_multiplier,
        "target_modules": args.target_modules,
        "precision": "bf16",
        "loss_type": "grpo",
        "versions": {lib: version(lib) for lib in ("torch", "transformers", "trl", "peft", "wandb")},
        "wandb_id": previous["wandb_id"] if previous else uuid4().hex,
        "wandb_project": args.wandb_project,
        "files": fingerprint(),
    }

    if previous is not None and (
        args.steps < previous["max_steps"] or manifest != {**previous, "max_steps": args.steps}
    ):
        raise ValueError("On resume, keep the run settings and inputs. --steps may be increased.")
    
    write_json(manifest_path, manifest)
    saves = [p.parent for p in root.glob("checkpoint-*/game-save-complete")]
    latest = max(saves, key=lambda p: int(p.name.split("-")[-1]), default=None)
    if args.resume:
        checkpoint_step = int(latest.name.split("-")[-1]) if latest else 0
        archive_uncheckpointed_groups(args.records_dir, checkpoint_step)
    
    config = GRPOConfig(
        output_dir=str(root),
        run_name=root.name,
        seed=args.seed,
        data_seed=args.seed,
        per_device_train_batch_size=args.group_size,
        num_generations=args.group_size,
        gradient_accumulation_steps=1,
        num_iterations=1,
        learning_rate=args.learning_rate,
        loss_type="grpo",
        temperature=1.0,
        beta=0.0,
        max_completion_length=args.max_new_tokens,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_steps=args.steps,
        logging_steps=1,
        save_steps=args.save_steps,
        report_to=["wandb"] if args.wandb_mode != "disabled" else [],
        weight_decay=0.0,
        lr_scheduler_type="constant",
        remove_unused_columns=False,
    )

    trainer = GameTrainer(
        model=policy.model,
        args=config,
        reward_funcs=training_returns,
        train_dataset=Dataset.from_dict({"prompt": splits["train"]}),
        processing_class=policy.tokenizer,
    )
    trainer.max_attempts = args.max_attempts
    trainer.turn_bonus = args.turn_bonus
    trainer.records_dir = args.records_dir
    trainer.policy = policy
    trainer.cards = cards
    trainer.add_callback(UpdateAudit(trainer))
    run = None
    
    if args.wandb_mode != "disabled":
        run = wandb.init(
            project=args.wandb_project,
            name=root.name,
            dir=str(root),
            id=manifest["wandb_id"],
            mode=args.wandb_mode,
            resume="allow" if args.wandb_mode == "online" else None,
        )
        run.config.update(manifest, allow_val_change=True)
        run.define_metric("rollout/*", step_metric="rollout/index")
    try:
        trainer.train(resume_from_checkpoint=str(latest) if args.resume and latest else None)
        trainer.save_model(str(root / "adapter"))
        history = trainer.state.log_history
        groups = [row for row in history if "game/mixed_group" in row]
        summary = {
            "groups": len(groups),
            "mixed_groups": sum(int(row["game/mixed_group"]) for row in groups),
            "signal_groups": sum(int(row["game/signal_group"]) for row in groups),
            "updated_groups": sum(row.get("game/adapter_update_l2", 0) > 0 for row in groups),
            "failed_games": sum(int(row["game/failed"]) for row in groups),
            "adapter_change_verified": any(row.get("game/adapter_update_l2", 0) > 0 for row in history),
        }
        write_json(args.records_dir / "summary.json", summary)
        print(json.dumps(summary, indent=2))
        if run is not None:
            run.summary.update(summary)

    except BaseException:
        if run is not None:
            run.finish(exit_code=1)
        raise
    
    if run is not None:
        run.finish()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output-dir", type=Path, help="Override the checkpoint and adapter directory")
    cli.add_argument("--revision", help="HF checkpoint revision (resolved commit is recorded)")
    cli.add_argument("--steps", type=int, help="Number of rollout groups")
    cli.add_argument("--group-size", type=int)
    cli.add_argument("--rank", type=int)
    cli.add_argument("--learning-rate", type=float)
    cli.add_argument("--turn-bonus", type=float, help="Training reward for each nonterminal turn")
    cli.add_argument("--save-steps", type=int)
    cli.add_argument("--resume", action="store_true")
    cli.add_argument("--wandb-project", default=os.getenv("WANDB_PROJECT", "rl-who-am-i"))
    cli.add_argument(
        "--wandb-mode", choices=["online", "offline", "disabled"], default=os.getenv("WANDB_MODE", "online")
    )
    args = parse_pilot_args(cli, "train")
    if int(os.getenv("WORLD_SIZE", "1")) != 1 or torch.cuda.device_count() != 1:
        cli.error("Expose exactly one GPU, for example CUDA_VISIBLE_DEVICES=0")

    args.run_id = args.run_id or (args.output_dir.resolve().name if args.output_dir else "pilot")
    args.output_dir = (args.output_dir or GRPO / "outputs" / args.run_id).resolve()
    args.records_dir = GRPO / "records" / args.run_id / "train"

    if args.output_dir.is_relative_to(GRPO / "records"):
        cli.error("Choose a checkpoint directory outside records/.")
        
    with run_lock(args.output_dir), run_lock(args.records_dir):
        train(args)


if __name__ == "__main__":
    main()
