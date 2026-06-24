"""grpo — проверяемая реализация GRPO и DPO для выравнивания LLM.

Игрушечный стенд (CPU, seeded): доказательство МЕХАНИКИ лоссов, не SOTA.
"""
from grpo.dpo import dpo_loss, implicit_reward, preference_accuracy
from grpo.grpo import grpo_advantage, grpo_loss, kl_penalty

__all__ = [
    "dpo_loss",
    "implicit_reward",
    "preference_accuracy",
    "grpo_advantage",
    "grpo_loss",
    "kl_penalty",
]
