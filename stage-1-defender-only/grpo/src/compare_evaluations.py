"""
모델을 불러오지 않고 저장된 Stage-1 평가 결과를 인물과 시드별로 비교합니다.
"""

import argparse
import json
from pathlib import Path


def read_results(directory):
    settings = json.loads((directory / "evaluation.json").read_text())
    rewards = {}
    for person in settings["people"]:
        for seed in range(settings["seed"], settings["seed"] + settings["repeats"]):
            path = directory / f"{person}-seed{seed}.json"
            game = json.loads(path.read_text())
            if (game["person_id"], game["seed"]) != (person, seed):
                raise ValueError(f"Unexpected person or seed in {path}")
            
            reward = game["reward"]
            if reward not in (-1, 1, None) or (reward is None) != bool(game["error"]):
                raise ValueError(f"Invalid game outcome in {path}")
            
            rewards[person, seed] = reward

    return settings, rewards


def compare(before_dir, after_dir):
    before_settings, before = read_results(before_dir)
    after_settings, after = read_results(after_dir)
    for key in (before_settings.keys() | after_settings.keys()) - {"run_id", "adapter_sha256", "people"}:
        if before_settings.get(key) != after_settings.get(key):
            raise ValueError(f"Evaluation conditions differ: {key}")
        
    if before.keys() != after.keys():
        raise ValueError("Evaluation person/seed pairs differ.")

    transitions = {
        (-1, 1): "loss_to_win",
        (1, -1): "win_to_loss",
        (1, 1): "both_won",
        (-1, -1): "both_lost",
        (None, 1): "only_before_failed",
        (None, -1): "only_before_failed",
        (1, None): "only_after_failed",
        (-1, None): "only_after_failed",
        (None, None): "both_failed",
    }
    counts = dict.fromkeys(transitions.values(), 0)
    for key, old in before.items():
        counts[transitions[old, after[key]]] += 1
        
    completed = sum(counts[k] for k in ("loss_to_win", "win_to_loss", "both_lost", "both_won"))
    result = {"pairs": len(before), "both_completed": completed, **counts}
    for label, rewards in (("before", before), ("after", after)):
        wins = sum(reward == 1 for reward in rewards.values())
        n = sum(reward is not None for reward in rewards.values())
        result[label] = {
            "completed": n, "wins": wins,
            "completion_rate": n / len(rewards),
            "defender_win_rate": wins / n if n else None,
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(compare(args.before, args.after), indent=2))
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")
