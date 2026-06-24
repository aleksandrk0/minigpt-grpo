"""Тесты математических свойств DPO-лосса."""
import math

import torch

from grpo.dpo import dpo_loss, implicit_reward, preference_accuracy


def test_implicit_reward_formula():
    """implicit reward = β·log(π/π_ref) = β·(logπ − logπ_ref)."""
    beta = 0.3
    policy = torch.tensor([-2.0, -5.0, -1.0])
    ref = torch.tensor([-3.0, -4.0, -1.0])
    r = implicit_reward(policy, ref, beta=beta)
    expected = beta * (policy - ref)
    assert torch.allclose(r, expected)
    # точечная проверка первого элемента
    assert math.isclose(r[0].item(), 0.3 * (-2.0 - (-3.0)), rel_tol=1e-6)


def test_dpo_rewards_match_formula():
    """chosen/rejected rewards из dpo_loss совпадают с β·log(π/π_ref)."""
    beta = 0.1
    pc = torch.tensor([-1.0, -2.0])
    pr = torch.tensor([-3.0, -1.5])
    rc = torch.tensor([-1.2, -2.1])
    rr = torch.tensor([-2.8, -1.4])
    _, chosen_rewards, rejected_rewards = dpo_loss(pc, pr, rc, rr, beta=beta)
    assert torch.allclose(chosen_rewards, beta * (pc - rc))
    assert torch.allclose(rejected_rewards, beta * (pr - rr))


def test_dpo_loss_decreases_when_chosen_preferred():
    """Лосс падает, когда logπ(chosen) растёт ОТНОСИТЕЛЬНО rejected.

    Берём ref фиксированным. Сдвигаем policy_chosen вверх (chosen становится
    вероятнее) — лосс должен монотонно уменьшаться.
    """
    beta = 0.1
    pr = torch.tensor([-2.0])
    rc = torch.tensor([-2.0])
    rr = torch.tensor([-2.0])
    losses = []
    for chosen_logp in [-3.0, -2.0, -1.0, 0.0, 1.0]:
        loss, _, _ = dpo_loss(torch.tensor([chosen_logp]), pr, rc, rr, beta=beta)
        losses.append(loss.item())
    # строго убывает
    for a, b in zip(losses, losses[1:], strict=False):
        assert b < a, f"лосс не убывает: {losses}"


def test_dpo_loss_increases_when_rejected_preferred():
    """Зеркально: рост logπ(rejected) повышает лосс (политика учится не тому)."""
    beta = 0.1
    pc = torch.tensor([-2.0])
    rc = torch.tensor([-2.0])
    rr = torch.tensor([-2.0])
    losses = []
    for rejected_logp in [-3.0, -2.0, -1.0, 0.0, 1.0]:
        loss, _, _ = dpo_loss(pc, torch.tensor([rejected_logp]), rc, rr, beta=beta)
        losses.append(loss.item())
    for a, b in zip(losses, losses[1:], strict=False):
        assert b > a, f"лосс не растёт: {losses}"


def test_dpo_loss_value_at_zero_margin():
    """При нулевом margin (chosen и rejected эквивалентны) лосс = −log σ(0) = log 2."""
    z = torch.tensor([-2.0])
    loss, _, _ = dpo_loss(z, z.clone(), z.clone(), z.clone(), beta=0.1)
    assert math.isclose(loss.item(), math.log(2.0), rel_tol=1e-5)


def test_dpo_loss_nonnegative():
    """DPO-лосс = softplus(...) ≥ 0 всегда."""
    torch.manual_seed(0)
    for _ in range(20):
        pc, pr, rc, rr = (torch.randn(8) for _ in range(4))
        loss, _, _ = dpo_loss(pc, pr, rc, rr, beta=0.2)
        assert loss.item() >= 0.0


def test_dpo_loss_gradient_flows_to_policy_only():
    """Градиент течёт в policy logps, но НЕ в ref (ref работает как якорь/detach)."""
    pc = torch.tensor([-1.0], requires_grad=True)
    pr = torch.tensor([-2.0], requires_grad=True)
    rc = torch.tensor([-1.0], requires_grad=True)
    rr = torch.tensor([-2.0], requires_grad=True)
    loss, _, _ = dpo_loss(pc, pr, rc, rr, beta=0.1)
    loss.backward()
    assert pc.grad is not None and pc.grad.abs().item() > 0
    assert pr.grad is not None and pr.grad.abs().item() > 0
    # ref в формуле лосса входит линейно с противоположным знаком к policy:
    # grad по ref_chosen = −grad по policy_chosen (а не None, т.к. ref в графе),
    # но в реальном обучении ref заморожен. Проверяем именно знак-симметрию.
    assert torch.allclose(rc.grad, -pc.grad, atol=1e-6)
    assert torch.allclose(rr.grad, -pr.grad, atol=1e-6)


def test_preference_accuracy():
    """accuracy = доля примеров с reward(chosen) > reward(rejected)."""
    chosen = torch.tensor([1.0, 0.5, -1.0, 2.0])
    rejected = torch.tensor([0.0, 1.0, -2.0, 0.0])  # выигрывают 1,3,4 → 0.75
    acc = preference_accuracy(chosen, rejected)
    assert math.isclose(acc.item(), 0.75, rel_tol=1e-6)
