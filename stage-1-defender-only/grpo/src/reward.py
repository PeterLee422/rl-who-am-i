"""
Defender의 학습 보상과 그룹 내 advantage를 계산합니다.
"""

from math import fsum
from statistics import mean, stdev


def score_episode(game, turn_bonus):
    """
    게임이 다음 턴으로 이어질 때만 해당 턴에 보너스를 준다.
    """
    if game.reward is None:
        return None, None
    if not game.trace:
        raise ValueError("A completed game must have at least one recorded turn.")
    turn_rewards = [turn_bonus] * (len(game.trace) - 1) + [game.reward]
    return turn_rewards, fsum(turn_rewards)


def training_returns(episodes):
    return [game.training_return for game in episodes]


def advantages(rewards):
    """
    답변자의 답변 횟수와 관계없이 게임 한 판을 표본 하나로 계산한다.
    """
    if len(rewards) < 2:
        raise ValueError("GRPO requires at least two completed games.")
    
    center, scale = mean(rewards), stdev(rewards)
    
    return [(reward - center) / (scale + 1e-4) for reward in rewards]
