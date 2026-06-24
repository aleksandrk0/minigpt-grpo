"""Тесты математических свойств GRPO: групп-преимущество и KL-штраф."""
import torch

from grpo.grpo import grpo_advantage, grpo_loss, kl_penalty


def test_advantage_zero_mean_per_group():
    """Среднее преимущество ВНУТРИ каждой группы = 0 (ключевое свойство baseline)."""
    rewards = torch.tensor([1.0, 2.0, 3.0, 10.0, 20.0, 30.0])
    group_ids = torch.tensor([0, 0, 0, 1, 1, 1])
    adv = grpo_advantage(rewards, group_ids, normalize_std=False)
    for g in torch.unique(group_ids):
        mask = group_ids == g
        assert torch.allclose(adv[mask].mean(), torch.tensor(0.0), atol=1e-6)


def test_advantage_zero_mean_per_group_with_std():
    """С нормализацией на std: всё ещё zero-mean, и unit-std внутри группы."""
    rewards = torch.tensor([1.0, 2.0, 3.0, 100.0, 200.0, 300.0])
    group_ids = torch.tensor([0, 0, 0, 1, 1, 1])
    adv = grpo_advantage(rewards, group_ids, normalize_std=True)
    for g in torch.unique(group_ids):
        mask = group_ids == g
        assert torch.allclose(adv[mask].mean(), torch.tensor(0.0), atol=1e-5)
        # std (biased) ≈ 1 после z-нормировки
        assert torch.allclose(
            adv[mask].std(unbiased=False), torch.tensor(1.0), atol=1e-3
        )


def test_advantage_independent_across_groups():
    """Преимущество одной группы не зависит от масштаба наград другой группы."""
    r1 = torch.tensor([1.0, 2.0, 3.0, 0.0, 0.0, 0.0])
    r2 = torch.tensor([1.0, 2.0, 3.0, 999.0, 999.0, 999.0])
    gids = torch.tensor([0, 0, 0, 1, 1, 1])
    a1 = grpo_advantage(r1, gids, normalize_std=False)
    a2 = grpo_advantage(r2, gids, normalize_std=False)
    # группа 0 идентична в обоих случаях
    assert torch.allclose(a1[:3], a2[:3])


def test_advantage_degenerate_group_no_nan():
    """Вырожденная группа (одинаковые награды) → нулевое преимущество, без NaN."""
    rewards = torch.tensor([5.0, 5.0, 5.0])
    gids = torch.tensor([0, 0, 0])
    adv = grpo_advantage(rewards, gids, normalize_std=True)
    assert torch.isfinite(adv).all()
    assert torch.allclose(adv, torch.zeros_like(adv), atol=1e-3)


def test_kl_penalty_nonnegative():
    """KL-штраф (k3-оценка) поэлементно ≥ 0 при любых logps."""
    torch.manual_seed(0)
    for _ in range(50):
        policy = torch.randn(16)
        ref = torch.randn(16)
        kl = kl_penalty(policy, ref)
        assert (kl >= -1e-6).all(), f"найден отрицательный KL: {kl.min().item()}"


def test_kl_zero_when_policy_equals_ref():
    """При π_θ = π_ref KL = 0 ровно (нет якорного штрафа)."""
    logps = torch.randn(32)
    kl = kl_penalty(logps, logps.clone())
    assert torch.allclose(kl, torch.zeros_like(kl), atol=1e-6)


def test_kl_increases_with_divergence():
    """Чем дальше policy от ref, тем больше KL-штраф (монотонность по |Δ|)."""
    ref = torch.tensor([0.0])
    prev = -1.0
    for delta in [0.0, 0.5, 1.0, 2.0]:
        kl = kl_penalty(torch.tensor([delta]), ref).item()  # policy = ref+delta
        assert kl >= prev
        prev = kl


def test_grpo_loss_pushes_up_positive_advantage():
    """Положительное преимущество → лосс снижается при росте logπ(action).

    ratio растёт с policy_logp; при A>0 −min(...) убывает (вплоть до клиппинга).
    """
    old = torch.tensor([-1.0])
    ref = torch.tensor([-1.0])
    adv = torch.tensor([1.0])  # хорошее действие
    losses = []
    for pl in [-1.3, -1.1, -1.0, -0.95]:  # в пределах clip-региона
        loss, _ = grpo_loss(
            torch.tensor([pl]), old, ref, adv, beta=0.0, clip_eps=0.2
        )
        losses.append(loss.item())
    for a, b in zip(losses, losses[1:], strict=False):
        assert b <= a + 1e-7, f"лосс не убывает при A>0: {losses}"


def test_grpo_loss_pushes_down_negative_advantage():
    """Отрицательное преимущество → лосс растёт при росте logπ(action)."""
    old = torch.tensor([-1.0])
    ref = torch.tensor([-1.0])
    adv = torch.tensor([-1.0])  # плохое действие
    losses = []
    for pl in [-1.2, -1.1, -1.0, -0.9]:
        loss, _ = grpo_loss(
            torch.tensor([pl]), old, ref, adv, beta=0.0, clip_eps=0.2
        )
        losses.append(loss.item())
    for a, b in zip(losses, losses[1:], strict=False):
        assert b >= a - 1e-7, f"лосс не растёт при A<0: {losses}"


def test_grpo_clipping_caps_objective():
    """PPO-клиппинг ограничивает вклад при ratio далеко за 1+ε (A>0)."""
    old = torch.tensor([0.0])
    ref = torch.tensor([0.0])
    adv = torch.tensor([1.0])
    # огромный logp → ratio ≫ 1+ε; клипнутая ветвь должна ограничить objective
    loss_far, _ = grpo_loss(torch.tensor([5.0]), old, ref, adv, beta=0.0, clip_eps=0.2)
    loss_edge, _ = grpo_loss(
        torch.tensor([0.1823]), old, ref, adv, beta=0.0, clip_eps=0.2
    )  # ratio≈1.2 = граница клипа
    # за границей клипа objective = −1.2·A постоянно → лоссы близки
    assert abs(loss_far.item() - loss_edge.item()) < 1e-3


def test_grpo_loss_equals_kl_when_zero_advantage():
    """При A=0 PG-член = 0, остаётся только β·KL. При π=ref лосс = 0."""
    logps = torch.randn(8)
    adv = torch.zeros(8)
    loss, metrics = grpo_loss(logps, logps.clone(), logps.clone(), adv, beta=0.1)
    assert torch.allclose(loss, torch.tensor(0.0), atol=1e-6)
    assert torch.allclose(metrics["kl"], torch.tensor(0.0), atol=1e-6)


def test_grpo_loss_2d_logps_broadcast():
    """Per-token logps (N,T): advantage (N,) корректно бродкастится по токенам."""
    n, t = 4, 6
    policy = torch.randn(n, t)
    old = policy.clone()
    ref = policy.clone()
    adv = torch.tensor([1.0, -1.0, 0.5, -0.5])
    loss, _ = grpo_loss(policy, old, ref, adv, beta=0.0)
    assert loss.dim() == 0  # скаляр
    assert torch.isfinite(loss)
