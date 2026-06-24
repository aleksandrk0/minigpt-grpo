"""GRPO — Group Relative Policy Optimization.

GRPO (DeepSeekMath / DeepSeek-R1) — это вариант PPO, который УБИРАЕТ value-сеть
(критика). Вместо обучаемого baseline он генерирует ГРУППУ из G ответов на один
промпт, оценивает их reward-моделью и берёт baseline как СРЕДНЕЕ по группе:

    A_i = ( r_i − mean_group(r) ) / ( std_group(r) + eps )          (group-relative advantage)

Это «бесплатный» baseline: внутри группы среднее преимущество = 0, поэтому
обновление подталкивает вверх ответы лучше среднего и вниз — хуже среднего.
Никакой отдельной сети ценности обучать не нужно.

Суррогатный лосс (per-token, с PPO-клиппингом и KL-якорем к π_ref):

    ratio_t   = π_θ(a_t) / π_θ_old(a_t)
    L_pg      = − E_t[ min( ratio_t·A , clip(ratio_t, 1−ε, 1+ε)·A ) ]
    L         = L_pg + β · KL[ π_θ ‖ π_ref ]

KL оценивается несмещённым per-token приближением Шульмана (k3 ≥ 0):

    KL ≈ E_t[ exp(logπ_ref − logπ_θ) − (logπ_ref − logπ_θ) − 1 ]    (всегда ≥ 0)

KL-член — это reward-якорь: он штрафует уход от референс-политики и защищает
от reward hacking (когда политика эксплуатирует дыры reward-модели, генерируя
бессмысленный, но «высоконаграждаемый» текст).

Ссылки: Shao et al., 2024, "DeepSeekMath" (arXiv:2402.03300);
Schulman, "Approximating KL Divergence" (k3-оценка).
"""
from __future__ import annotations

import torch


def grpo_advantage(
    rewards: torch.Tensor,
    group_ids: torch.Tensor,
    normalize_std: bool = True,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Групп-нормированное преимущество БЕЗ value-сети.

    Аргументы:
        rewards       : (N,) скалярные награды по каждому сэмплу (ответу).
        group_ids     : (N,) целочисленный id группы (промпта) для каждого сэмпла.
        normalize_std : делить ли на std группы (z-score). Если False — только
                        вычитание среднего (тоже даёт zero-mean baseline).
        eps           : защита от деления на ноль (вырожденная группа).

    Возвращает:
        advantages : (N,) преимущество. Внутри каждой группы среднее = 0.
    """
    rewards = rewards.float()
    group_ids = group_ids.long()
    advantages = torch.empty_like(rewards)

    # по каждой уникальной группе — центрируем (и опц. масштабируем)
    for g in torch.unique(group_ids):
        mask = group_ids == g
        r = rewards[mask]
        centered = r - r.mean()
        if normalize_std and r.numel() > 1:
            centered = centered / (r.std(unbiased=False) + eps)
        advantages[mask] = centered

    return advantages


def kl_penalty(
    policy_logps: torch.Tensor,
    ref_logps: torch.Tensor,
) -> torch.Tensor:
    """Несмещённая per-token оценка KL[π_θ‖π_ref] (k3, Schulman). Поэлементно ≥ 0.

    KL ≈ exp(Δ) − Δ − 1,  где Δ = logπ_ref − logπ_θ.
    При π_θ = π_ref (Δ = 0) даёт ровно 0. Это выпуклая ветвь, поэтому ≥ 0 всегда.
    """
    log_ratio = ref_logps - policy_logps  # Δ = logπ_ref − logπ_θ
    return torch.exp(log_ratio) - log_ratio - 1.0


def grpo_loss(
    policy_logps: torch.Tensor,
    old_logps: torch.Tensor,
    ref_logps: torch.Tensor,
    advantages: torch.Tensor,
    beta: float = 0.04,
    clip_eps: float = 0.2,
    reduction: str = "mean",
):
    """GRPO суррогатный лосс: PPO-клиппинг + KL-якорь к ref-политике (per-token).

    Все *_logps — per-token log-вероятности выбранного действия, форма (N,) или
    (N, T). advantages — (N,) на сэмпл (broadcast по токенам).

    Аргументы:
        policy_logps : log π_θ(a)         — с градиентом.
        old_logps    : log π_θ_old(a)     — политика, которой собирали роллауты (detach).
        ref_logps    : log π_ref(a)       — замороженный референс (detach).
        advantages   : (N,) групп-нормированное преимущество.
        beta         : вес KL-штрафа.
        clip_eps     : ε PPO-клиппинга.
        reduction    : 'mean' | 'sum' | 'none'.

    Возвращает:
        loss    : скаляр (или поэлементно при 'none').
        metrics : dict с pg_loss, kl, ratio_mean (для логирования).
    """
    old_logps = old_logps.detach()
    ref_logps = ref_logps.detach()

    # advantage на сэмпл → broadcast на токены, если logps двумерные
    adv = advantages
    if policy_logps.dim() == 2 and advantages.dim() == 1:
        adv = advantages.unsqueeze(1)

    # 1. importance ratio π_θ/π_θ_old (в лог-пространстве для стабильности)
    ratio = torch.exp(policy_logps - old_logps)

    # 2. PPO-клиппинг: берём минимум клипнутой и неклипнутой оценки
    unclipped = ratio * adv
    clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
    pg_per_token = -torch.minimum(unclipped, clipped)

    # 3. KL-штраф к ref (k3, ≥ 0 поэлементно)
    kl_per_token = kl_penalty(policy_logps, ref_logps)

    per_token = pg_per_token + beta * kl_per_token

    if reduction == "mean":
        loss = per_token.mean()
    elif reduction == "sum":
        loss = per_token.sum()
    elif reduction == "none":
        loss = per_token
    else:
        raise ValueError(f"unknown reduction: {reduction}")

    metrics = {
        "pg_loss": pg_per_token.mean().detach(),
        "kl": kl_per_token.mean().detach(),
        "ratio_mean": ratio.mean().detach(),
    }
    return loss, metrics
