"""
단일 GPU에서 Defender의 multi-turn 게임을 학습하는 TRL Trainer
"""

import time
from pathlib import Path

import torch
import wandb
from transformers import TrainerCallback
from trl import GRPOTrainer

from .config import DEFAULTS
from .reward import advantages, score_episode
from .rollout import metrics, play_episode, save_games


class GameTrainer(GRPOTrainer):
    """
    각 답변이 생성된 시점의 문맥을 사용해 TRL의 Clipping된 GRPO loss를 계산합니다.
    """

    max_attempts = DEFAULTS["game"]["max_attempts"]
    turn_bonus = DEFAULTS["train"]["turn_bonus"]

    def collect_group(self, person_id, step):
        seed = self.args.seed + step - 1
        opening = {}
        games = []
        for branch in range(self.num_generations):
            game = play_episode(
                self.policy,
                self.cards,
                person_id,
                seed,
                branch,
                training=True,
                opening=opening,
                max_attempts=self.max_attempts,
            )
            game.turn_rewards, game.training_return = score_episode(game, self.turn_bonus)
            games.append(game)
            progress = metrics([game])
            if game.training_return is not None:
                progress["training_return"] = game.training_return
            
            print(
                f"Group {step} · {person_id} · game {branch + 1}/{self.num_generations} · "
                f"{game.error or game.reward} · {progress['generated_tokens']} tokens",
                flush=True,
            )
            if wandb.run is not None:
                wandb.run.log(
                    {
                        "rollout/index": (step - 1) * self.num_generations + branch + 1,
                        **{f"rollout/{k}": v for k, v in progress.items()},
                    }
                )

        return games

    def backward_episode(self, model, game, advantage, group_size):
        device = self.accelerator.device
        total_loss = torch.zeros((), device=device)
        token_count = sum(len(answer.tokens) for answer in game.answers)
        if not token_count:
            raise RuntimeError("A completed game has no trainable Defender tokens.")

        for answer in game.answers:
            prompt = torch.tensor([answer.context], device=device)
            completion = torch.tensor([answer.tokens], device=device)
            batch = {
                "prompt_ids": prompt,
                "prompt_mask": torch.ones_like(prompt),
                "completion_ids": completion,
                "completion_mask": torch.ones_like(completion),
                "old_per_token_logps": torch.tensor([answer.logprobs], device=device),
                "advantages": torch.tensor([advantage], device=device),
            }
            # 한 판 안에서는 답변 토큰 전체에 걸쳐 손실을 평균하고, 같은 그룹의 각 판에는 동일한 가중치를 준다.
            weight = len(answer.tokens) / (token_count * group_size)
            with self.compute_loss_context_manager():
                loss = self.compute_loss(model, batch) * weight

            self.accelerator.backward(loss)
            total_loss += loss.detach()

        return total_loss

    def training_step(self, model, inputs, num_items_in_batch=None):
        people = {row["prompt"] for row in inputs}
        if len(people) != 1 or len(inputs) != self.num_generations:
            raise RuntimeError("Expected one complete TRL repeat-sampler group on one GPU.")

        step = self.state.global_step + 1
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        model.eval()
        games = self.collect_group(people.pop(), step)
        model.train()

        returns = self.reward_funcs[0](games)
        complete = None not in returns
        has_signal = complete and len(set(returns)) > 1
        mixed_outcomes = complete and len({game.reward for game in games}) > 1
        self.last_group_has_signal = has_signal
        summary = metrics(games)
        summary.update(
            group_step=step,
            complete_group=int(complete),
            mixed_group=int(mixed_outcomes),
            signal_group=int(has_signal)
        )

        completed_returns = [value for value in returns if value is not None]
        if completed_returns:
            summary["mean_training_return"] = sum(completed_returns) / len(completed_returns)

        path = self.records_dir / f"group-{step:06d}.json"
        self.pending_group = path, games, summary
        save_games(path, games, {**summary, "adapter_updated": None})

        total_loss = torch.zeros((), device=self.accelerator.device)
        if has_signal:
            for game, advantage in zip(games, advantages(returns), strict=True):
                total_loss += self.backward_episode(model, game, advantage, len(games))

        torch.cuda.synchronize()
        summary["rollout_and_backward_seconds"] = time.perf_counter() - started
        summary["peak_gpu_gib"] = torch.cuda.max_memory_allocated() / 2**30
        
        for key, value in summary.items():
            self._metrics["train"][f"game/{key}"].append(value)
        
        self._step += 1
        
        return total_loss


class UpdateAudit(TrainerCallback):
    """
    그룹별 어댑터 가중치 변화량을 기록하고 저장이 끝난 체크포인트에 완료 표시를 남깁니다.
    """

    def __init__(self, trainer):
        self.trainer = trainer
        self.before = {}

    def on_step_begin(self, args, state, control, **kwargs):
        self.started = time.perf_counter()

    def on_pre_optimizer_step(self, args, state, control, model, **kwargs):
        if self.trainer.last_group_has_signal:
            self.before = {
                name: p.detach().clone() for name, p in model.named_parameters() if p.requires_grad
            }

    def on_optimizer_step(self, args, state, control, model, **kwargs):
        change = 0.0
        if self.before:
            with torch.no_grad():
                squares = [
                    (p - self.before[n]).float().square().sum()
                    for n, p in model.named_parameters()
                    if n in self.before
                ]
                change = torch.stack(squares).sum().sqrt().item()
            self.before.clear()

        self.trainer._metrics["train"]["game/adapter_update_l2"].append(change)
        path, games, summary = self.trainer.pending_group
        
        save_games(
            path,
            games,
            {
                **summary,
                "adapter_update_l2": change,
                "adapter_updated": change > 0
            }
        )
        self.trainer.pending_group = None

        torch.cuda.synchronize()
        self.trainer._metrics["train"]["game/step_seconds"].append(time.perf_counter() - self.started)
        self.trainer._metrics["train"]["game/step_peak_gpu_gib"].append(
            torch.cuda.max_memory_allocated() / 2**30
        )

    def on_save(self, args, state, control, **kwargs):
        path = Path(args.output_dir) / f"checkpoint-{state.global_step}"
        (path / "game-save-complete").touch()
