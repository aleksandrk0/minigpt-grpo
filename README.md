# minigpt-grpo — проверяемая механика GRPO и DPO

Компактная, **математически корректная** реализация двух методов выравнивания
LLM — **GRPO** (Group Relative Policy Optimization) и **DPO** (Direct Preference
Optimization). Цель репозитория — доказать **механику** лоссов unit-тестами и
игрушечным обучением на CPU, а не показать SOTA. В духе
[`mini-llm-distributed`](https://github.com/aleksandrk0): сначала корректность,
потом масштаб.

- Чистый PyTorch, **запускается на CPU за секунды**, фиксированный seed.
- Никаких скачиваний моделей, никакого vLLM, никакого GPU.
- Главная ценность — **тесты математических свойств** лоссов.

```bash
pip install -e ".[dev]"
pytest            # 20 тестов: свойства DPO/GRPO
python toy_train.py   # игрушечное обучение: reward растёт, лосс падает
```

---

## 1. Математика простыми словами

### DPO — обучение на преференциях без reward-модели

У нас есть пары ответов: `chosen` (人 предпочёл) ≻ `rejected`. Классический RLHF
обучил бы отдельную reward-модель, потом гонял PPO. **DPO показывает, что этого
не нужно**: оптимальная политика модели Брэдли–Терри имеет замкнутую форму, и
«награду» можно восстановить прямо из самой политики:

```
r_θ(x, y) = β · log( π_θ(y|x) / π_ref(y|x) )      ← implicit reward
```

`π_ref` — замороженная референс-политика (обычно SFT-модель). Лосс — это просто
бинарная кросс-энтропия «chosen лучше rejected» по Брэдли–Терри:

```
L_DPO = − log σ( β · [ (logπ_θ(c) − logπ_ref(c)) − (logπ_θ(r) − logπ_ref(r)) ] )
```

- Растёт `logπ_θ(chosen)` относительно `rejected` → лосс падает.
- `log π_ref` вычитается из обеих веток → это **KL-якорь**: политика не улетает
  от исходной модели, даже без явного KL-члена.
- Реализован через `softplus(−z)` для численной стабильности (без overflow σ).

Код: [`src/grpo/dpo.py`](src/grpo/dpo.py).

### GRPO — PPO без критика (value-сети)

GRPO (DeepSeekMath / DeepSeek-R1) убирает обучаемую **value-сеть**. Вместо неё на
каждый промпт генерируется **группа** из G ответов, их оценивает reward-модель, а
baseline берётся как **среднее по группе**:

```
A_i = ( r_i − mean_group(r) ) / ( std_group(r) + eps )    ← group-relative advantage
```

Это «бесплатный» baseline: внутри группы среднее преимущество = 0, поэтому
обновление поднимает ответы лучше среднего и опускает хуже среднего — без
отдельной сети ценности. Суррогатный лосс — PPO-клиппинг плюс KL-якорь к `π_ref`:

```
ratio_t = π_θ(a_t) / π_θ_old(a_t)
L_pg    = − E_t[ min( ratio_t·A , clip(ratio_t, 1−ε, 1+ε)·A ) ]
L_GRPO  = L_pg + β · KL[ π_θ ‖ π_ref ]
```

KL оценивается несмещённым per-token приближением Шульмана (**k3**), которое
гарантированно ≥ 0:

```
KL ≈ E_t[ exp(Δ) − Δ − 1 ],   Δ = logπ_ref − logπ_θ
```

Код: [`src/grpo/grpo.py`](src/grpo/grpo.py).

### KL-якорь и reward hacking

И в DPO (через `log π_ref`), и в GRPO (через явный β·KL) присутствует **якорь к
референс-политике**. Без него RL-агент быстро находит **reward hacking** —
эксплуатирует дыры reward-модели, генерируя бессмысленный, но «высоконаграждаемый»
текст. KL-член штрафует уход от `π_ref` и держит политику в области, где
reward-модель ещё осмысленна.

---

## 2. Что доказано тестами

`pytest` — **20 тестов, все зелёные** (`20 passed`). Проверяются именно
математические свойства, а не «код не падает»:

### DPO ([`tests/test_dpo.py`](tests/test_dpo.py))

| Свойство | Тест |
|---|---|
| implicit reward = β·log(π/π_ref) | `test_implicit_reward_formula`, `test_dpo_rewards_match_formula` |
| лосс **падает**, когда chosen logp растёт относит. rejected | `test_dpo_loss_decreases_when_chosen_preferred` |
| лосс **растёт**, когда rejected становится вероятнее | `test_dpo_loss_increases_when_rejected_preferred` |
| при нулевом margin лосс = −log σ(0) = **log 2** | `test_dpo_loss_value_at_zero_margin` |
| лосс ≥ 0 всегда (softplus) | `test_dpo_loss_nonnegative` |
| градиент-симметрия policy/ref (ref как якорь) | `test_dpo_loss_gradient_flows_to_policy_only` |
| preference accuracy считается верно | `test_preference_accuracy` |

### GRPO ([`tests/test_grpo.py`](tests/test_grpo.py))

| Свойство | Тест |
|---|---|
| преимущество **zero-mean внутри каждой группы** | `test_advantage_zero_mean_per_group` |
| с std-нормировкой: zero-mean и unit-std | `test_advantage_zero_mean_per_group_with_std` |
| группы независимы (масштаб одной не влияет на другую) | `test_advantage_independent_across_groups` |
| вырожденная группа → нет NaN (защита eps) | `test_advantage_degenerate_group_no_nan` |
| **KL-штраф ≥ 0** при любых logps | `test_kl_penalty_nonnegative` |
| **при π=π_ref KL = 0** ровно | `test_kl_zero_when_policy_equals_ref` |
| KL монотонно растёт с расхождением | `test_kl_increases_with_divergence` |
| A>0 поднимает logπ(action), A<0 опускает | `test_grpo_loss_pushes_up/down_*` |
| PPO-клиппинг ограничивает objective за 1±ε | `test_grpo_clipping_caps_objective` |
| при A=0 остаётся только β·KL; при π=ref лосс=0 | `test_grpo_loss_equals_kl_when_zero_advantage` |
| per-token logps (N,T): advantage бродкастится | `test_grpo_loss_2d_logps_broadcast` |

---

## 3. Игрушечное обучение — лоссы реально учат

[`toy_train.py`](toy_train.py) — два seeded-демо на CPU (контекстный бандит:
для контекста `c` правильное действие — `c`, reward 1/0). Крошечная softmax-
политика (MLP 16 скрытых). Запуск `python toy_train.py`.

**GRPO** (групп-преимущество без критика, β·KL=0.02):

```
  step    0 | greedy_reward 0.500 | loss +0.0000 | KL 0.0000
  step   40 | greedy_reward 1.000 | loss +0.0142 | KL 0.7111
  step  199 | greedy_reward 1.000 | loss +0.0125 | KL 0.6248
  ИТОГ: greedy_reward 0.500 -> 1.000
```

**DPO** (implicit reward, β=0.1, относительно замороженного ref-снимка):

```
  step    0 | loss 0.6931 | pref_acc 0.000 | reward_margin +0.0000
  step   40 | loss 0.0909 | pref_acc 1.000 | reward_margin +2.6247
  step  199 | loss 0.0053 | pref_acc 1.000 | reward_margin +5.5773
  ИТОГ: loss 0.6931 -> 0.0053 | pref_acc 0.000 -> 1.000
```

Старт DPO-лосса = **0.6931 = log 2** — ровно теоретическое значение при нулевом
margin (π_θ = π_ref в начале). Это независимая проверка корректности формулы.
GRPO выводит greedy-политику с 0.5 до 1.0; DPO сводит лосс к ~0 и растит reward
margin. Скрипт завершается `assert`-проверками тренда (войдут в CI).

---

## 4. Честная граница

Это **игрушечный стенд на CPU**, доказывающий механику лоссов, а **не**
дообучение реальной LLM. На реальной задаче выравнивания добавляются компоненты,
которых здесь нет намеренно:

- **роллауты** генерируются батч-инференсом LLM (vLLM/TGI), а не сэмплингом из
  4-классного softmax;
- **reward model** (или верификатор для math/code) вместо синтетического 1/0;
- токенизация, маскирование промпта, длинные последовательности, нормировка KL по
  длине ответа;
- распределённое обучение, mixed precision, gradient checkpointing;
- настройка β, ε, group size, LR-расписания, эталонные датасеты преференций.

Здесь намеренно изолирована **только математика**: implicit reward, group-relative
advantage, PPO-клиппинг и KL-якорь — и доказано, что они корректны и учат.

---

## 5. Структура

```
src/grpo/
  dpo.py     dpo_loss, implicit_reward, preference_accuracy
  grpo.py    grpo_advantage, kl_penalty (k3), grpo_loss
tests/
  test_dpo.py    свойства DPO
  test_grpo.py   свойства GRPO
toy_train.py     seeded CPU-демо: reward растёт, лосс падает
```

## Ссылки

- Rafailov et al., 2023. *Direct Preference Optimization.* NeurIPS.
- Shao et al., 2024. *DeepSeekMath* (arXiv:2402.03300) — GRPO.
- Schulman. *Approximating KL Divergence* — несмещённая k3-оценка.

MIT License.
