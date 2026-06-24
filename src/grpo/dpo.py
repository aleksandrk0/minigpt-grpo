"""DPO — Direct Preference Optimization.

Идея: преференции (chosen ≻ rejected) можно учить БЕЗ отдельной reward-модели
и БЕЗ RL-цикла. DPO показывает, что оптимальная политика модели Брэдли–Терри
имеет замкнутую форму, а «награда» восстанавливается как

    r_θ(x, y) = β · log( π_θ(y|x) / π_ref(y|x) )                    (implicit reward)

Тогда вероятность «chosen лучше rejected» по Брэдли–Терри:

    P(c ≻ r) = σ( r_θ(x, c) − r_θ(x, r) )

а лосс — отрицательный лог-правдоподобие этой вероятности:

    L = −log σ( β · [ (logπ_θ(c) − logπ_ref(c)) − (logπ_θ(r) − logπ_ref(r)) ] )

π_ref — замороженная референс-политика (обычно SFT-модель). Она работает как
KL-якорь: вычитание log π_ref не даёт π_θ улететь далеко от исходной модели.

Ссылка: Rafailov et al., 2023, "Direct Preference Optimization" (NeurIPS).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def dpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    ref_chosen_logps: torch.Tensor,
    ref_rejected_logps: torch.Tensor,
    beta: float = 0.1,
    reduction: str = "mean",
):
    """DPO-лосс + implicit rewards.

    Аргументы — суммарные log-вероятности последовательности (сумма log p
    по токенам ответа), форма (B,):
        policy_chosen_logps   : log π_θ(chosen)
        policy_rejected_logps : log π_θ(rejected)
        ref_chosen_logps      : log π_ref(chosen)   (без градиента)
        ref_rejected_logps    : log π_ref(rejected) (без градиента)
        beta                  : температура β (сила KL-якоря; типично 0.1)
        reduction             : 'mean' | 'sum' | 'none'

    Возвращает:
        loss            : скаляр (или (B,) при reduction='none')
        chosen_rewards  : implicit reward β·log(π_θ/π_ref) для chosen, (B,)
        rejected_rewards: implicit reward для rejected, (B,)
    """
    # 1. log-отношения π_θ/π_ref (логарифм отношения = разность log)
    chosen_logratios = policy_chosen_logps - ref_chosen_logps
    rejected_logratios = policy_rejected_logps - ref_rejected_logps

    # 2. аргумент сигмоиды: разность implicit-наград, делённая на β
    logits = chosen_logratios - rejected_logratios

    # 3. −log σ(β·logits) численно стабильно через softplus:
    #    −log σ(z) = softplus(−z),  z = β·logits
    losses = F.softplus(-beta * logits)

    # 4. implicit rewards (для логирования/метрик accuracy и margin)
    chosen_rewards = beta * chosen_logratios.detach()
    rejected_rewards = beta * rejected_logratios.detach()

    if reduction == "mean":
        loss = losses.mean()
    elif reduction == "sum":
        loss = losses.sum()
    elif reduction == "none":
        loss = losses
    else:
        raise ValueError(f"unknown reduction: {reduction}")

    return loss, chosen_rewards, rejected_rewards


def implicit_reward(
    policy_logps: torch.Tensor,
    ref_logps: torch.Tensor,
    beta: float = 0.1,
) -> torch.Tensor:
    """Implicit reward DPO: r = β · log(π_θ / π_ref) = β · (logπ_θ − logπ_ref)."""
    return beta * (policy_logps - ref_logps)


def preference_accuracy(
    chosen_rewards: torch.Tensor,
    rejected_rewards: torch.Tensor,
) -> torch.Tensor:
    """Доля примеров, где implicit reward(chosen) > reward(rejected). Метрика, не лосс."""
    return (chosen_rewards > rejected_rewards).float().mean()
