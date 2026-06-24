"""Игрушечный CPU-стенд: доказательство, что GRPO/DPO-лоссы РЕАЛЬНО учат.

Два независимых демо (seeded, без скачивания моделей, секунды на CPU):

  [GRPO]  Контекстный бандит. Крошечная softmax-политика над дискретными
          действиями. На каждый «промпт» (контекст) генерируем ГРУППУ ответов,
          считаем reward, берём групп-нормированное преимущество (без критика)
          и обновляем политику grpo_loss. Reward должен расти по шагам.

  [DPO]   Преференции. Та же политика-скоринг над парами (chosen, rejected).
          Учим dpo_loss относительно ЗАМОРОЖЕННОГО ref-снимка. Растёт точность
          преференций (reward margin chosen−rejected) — лосс падает.

Запуск:
    python toy_train.py
"""
from __future__ import annotations

import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))   # запуск без install

import copy

import torch
import torch.nn as nn

from grpo.dpo import dpo_loss, preference_accuracy
from grpo.grpo import grpo_advantage, grpo_loss

SEED = 0


# ----------------------------------------------------------------------------
# Крошечная политика: контекст (one-hot) -> логиты над A действиями.
# ----------------------------------------------------------------------------
class TinyPolicy(nn.Module):
    def __init__(self, n_ctx: int, n_actions: int, hidden: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_ctx, hidden),
            nn.Tanh(),
            nn.Linear(hidden, n_actions),
        )

    def logits(self, ctx_onehot: torch.Tensor) -> torch.Tensor:
        return self.net(ctx_onehot)

    def logp(self, ctx_onehot: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """log π(action | ctx), форма (N,)."""
        logp_all = torch.log_softmax(self.logits(ctx_onehot), dim=-1)
        return logp_all.gather(1, actions.unsqueeze(1)).squeeze(1)


def onehot(idx: torch.Tensor, n: int) -> torch.Tensor:
    return torch.nn.functional.one_hot(idx, n).float()


# ----------------------------------------------------------------------------
# Синтетическая задача: для контекста c «правильное» действие = c (диагональ).
# reward = 1 за правильное действие, 0 иначе. Политика должна выучить диагональ.
# ----------------------------------------------------------------------------
def reward_fn(ctx: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    return (actions == ctx).float()


def run_grpo(steps: int = 200, n_ctx: int = 4, n_actions: int = 4, group_size: int = 8):
    print("=" * 64)
    print("[GRPO] контекстный бандит — групп-преимущество без value-сети")
    print("=" * 64)
    torch.manual_seed(SEED)
    policy = TinyPolicy(n_ctx, n_actions)
    opt = torch.optim.Adam(policy.parameters(), lr=0.05)

    # замороженный референс (стартовый снимок) — KL-якорь
    ref = copy.deepcopy(policy)
    for p in ref.parameters():
        p.requires_grad_(False)

    curve = []
    for step in range(steps):
        # 1. батч промптов; на каждый — группа сэмплированных действий
        ctx = torch.randint(0, n_ctx, (group_size,))
        ctx_oh = onehot(ctx, n_ctx)

        with torch.no_grad():
            probs = torch.softmax(policy.logits(ctx_oh), dim=-1)
            actions = torch.multinomial(probs, 1).squeeze(1)
            old_logp = policy.logp(ctx_oh, actions)
            ref_logp = ref.logp(ctx_oh, actions)

        rewards = reward_fn(ctx, actions)

        # 2. групп-нормированное преимущество (группа = контекст)
        adv = grpo_advantage(rewards, ctx, normalize_std=True)

        # 3. обновление по grpo_loss
        new_logp = policy.logp(ctx_oh, actions)
        loss, metrics = grpo_loss(
            new_logp, old_logp, ref_logp, adv, beta=0.02, clip_eps=0.2
        )
        opt.zero_grad()
        loss.backward()
        opt.step()

        # 4. оценка средней награды greedy-политики на всех контекстах
        if step % 20 == 0 or step == steps - 1:
            with torch.no_grad():
                all_ctx = torch.arange(n_ctx)
                greedy = policy.logits(onehot(all_ctx, n_ctx)).argmax(-1)
                acc = reward_fn(all_ctx, greedy).mean().item()
            curve.append((step, acc, loss.item(), metrics["kl"].item()))
            print(
                f"  step {step:4d} | greedy_reward {acc:.3f} | "
                f"loss {loss.item():+.4f} | KL {metrics['kl'].item():.4f}"
            )

    final_reward = curve[-1][1]
    print(f"  ИТОГ: greedy_reward {curve[0][1]:.3f} -> {final_reward:.3f}")
    return curve


def run_dpo(steps: int = 200, n_ctx: int = 4, n_actions: int = 4):
    print("=" * 64)
    print("[DPO] преференции — implicit reward + KL-якорь к ref")
    print("=" * 64)
    torch.manual_seed(SEED)
    policy = TinyPolicy(n_ctx, n_actions)
    opt = torch.optim.Adam(policy.parameters(), lr=0.05)

    ref = copy.deepcopy(policy)
    for p in ref.parameters():
        p.requires_grad_(False)

    curve = []
    batch = 16
    for step in range(steps):
        # 1. синтетические преференции: chosen = правильное действие (=ctx),
        #    rejected = случайное неправильное
        ctx = torch.randint(0, n_ctx, (batch,))
        ctx_oh = onehot(ctx, n_ctx)
        chosen = ctx.clone()
        rejected = (ctx + torch.randint(1, n_actions, (batch,))) % n_actions

        pc = policy.logp(ctx_oh, chosen)
        pr = policy.logp(ctx_oh, rejected)
        with torch.no_grad():
            rc = ref.logp(ctx_oh, chosen)
            rr = ref.logp(ctx_oh, rejected)

        # 2. DPO-лосс относительно замороженного ref
        loss, ch_rew, rej_rew = dpo_loss(pc, pr, rc, rr, beta=0.1)
        opt.zero_grad()
        loss.backward()
        opt.step()

        if step % 20 == 0 or step == steps - 1:
            with torch.no_grad():
                acc = preference_accuracy(ch_rew, rej_rew).item()
                margin = (ch_rew - rej_rew).mean().item()
            curve.append((step, loss.item(), acc, margin))
            print(
                f"  step {step:4d} | loss {loss.item():.4f} | "
                f"pref_acc {acc:.3f} | reward_margin {margin:+.4f}"
            )

    print(
        f"  ИТОГ: loss {curve[0][1]:.4f} -> {curve[-1][1]:.4f} | "
        f"pref_acc {curve[0][2]:.3f} -> {curve[-1][2]:.3f}"
    )
    return curve


def main():
    grpo_curve = run_grpo()
    print()
    dpo_curve = run_dpo()
    print()

    # машинно-проверяемые утверждения о тренде (для CI/самопроверки)
    grpo_first, grpo_last = grpo_curve[0][1], grpo_curve[-1][1]
    dpo_first_loss, dpo_last_loss = dpo_curve[0][1], dpo_curve[-1][1]
    print("ПРОВЕРКА ТРЕНДА:")
    print(f"  GRPO greedy_reward вырос: {grpo_first:.3f} -> {grpo_last:.3f} "
          f"[{'OK' if grpo_last > grpo_first else 'FAIL'}]")
    print(f"  DPO loss упал:           {dpo_first_loss:.4f} -> {dpo_last_loss:.4f} "
          f"[{'OK' if dpo_last_loss < dpo_first_loss else 'FAIL'}]")

    assert grpo_last > grpo_first, "GRPO не повысил reward"
    assert dpo_last_loss < dpo_first_loss, "DPO не снизил лосс"
    print("\nОба лосса реально учат политику. Игрушечный стенд пройден.")


if __name__ == "__main__":
    main()
