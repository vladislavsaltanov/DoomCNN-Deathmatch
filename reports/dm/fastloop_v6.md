# FastLoopNet v6: двухуровневая память и петля-интерпретатор

Ветка `experiment/fastloop-v6` от `efa4ed7` (`experiment/fastloop`). Коммит реализации и тестов: `7b3c20e`.
Длинных BC/PPO-прогонов не было: только тесты, 1024-шаговый PPO smoke и один диагностический матч MAP01.

## 1. Шаг 0: аудит v5

### 1.1 Что на самом деле делал `--zero-plan`

В v5 `trunk` обнулял `plan_vec` перед `policy_logits`, а `policy_logits` считал
`delta = plan_nav_head(plan)`. Для нулевого `plan` это `delta = bias`: флаг убирал вклад весов,
но **не bias**. Численная проверка на `C:/DoomCNN_ppo_v5/best.pt`:

- `max |zero_plan delta − bias| = 1.9e-7`;
- `max |вклад плана| = 0.209`;
- `fire/weapon` совпадают бит в бит;
- нормы bias: move `0.0243`, turn `0.0271` (максимум по логиту `0.0123/0.0131`).

Других путей от `W_t` к логитам при `--zero-plan` нет: `plan_vec` обнулён, `head` читает только
`h_actor`, сырого surprise в `z_out` у decoupled v5 нет; `W_t` продолжает обновляться, но на действия
не влияет. Байт-в-байт это подтверждает тест: `zero == reflex_logits`.

**Исправлено в v5 и v6:** `policy_logits` при `zero_plan` возвращает чистые reflex-логиты, без
`plan_nav_head` вообще (вес и bias). Старый тест v5 продолжает проходить; новый тест v6 проверяет
точное равенство. Прежние zero-plan цифры gate-check теперь недействительны как абляция «без плана»;
frozen-цифры не менялись.

### 1.2 Почему baseline и zero K=6 совпали по stuck, а frozen уменьшил его

Gate-check `best.pt`, 12 матчей на вариант, K=6:

| вариант | frags | stuck | | zero: frags | stuck | | frozen: frags | stuck |
|---|---:|---:|---|---:|---:|---|---:|---:|
| MAP01 | 3.17 | 11.3% | | 1.83 | 11.3% | | 3.00 | 10.9% |
| MAP03 | 4.50 | 12.7% | | 3.33 | 12.7% | | 4.33 | 4.9% |
| cig MAP02 | 4.08 | 23.0% | | 3.17 | 23.2% | | 4.25 | 11.3% |

На полном демо-матче MAP02 (1056 шагов, `best.pt`, тот же вход):

| режим | смена argmax move/turn vs baseline | средний \|residual\| |
|---|---|---:|
| zero-plan | 2 / 4 | 0.036 (только bias) |
| frozen | 0 / 0 | 0.391 (как baseline) |

Вывод: на MAP02 онлайн-`W_t` и так почти не меняет residual (`frozen` ≈ baseline, разрыв 5e-4),
а `zero-plan` убирает малый residual и оставляет крошечный bias. На MAP03/cig «frozen» — не
выключение памяти, а подмена онлайн-`W_t` на `W0` (другие чтения и другой surprise), и эта другая
политика случайно перестаёт застревать. Поэтому прежний frozen-рукав нельзя читать как «память
помогает»; он измеряет `W0` против онлайн-`W_t`, а zero-plan измерял «план без весов». Обе абляции
теперь разделены честно.

### 1.3 `plan_nav_head`: best.pt против BC ep6

| срез | best \|W\| / \|b\| | ep6 \|W\| / \|b\| | Δ \|dW\| / \|db\| |
|---|---|---:|---:|
| move (9) | 0.8292 / 0.0243 | 0.8268 / 0.0186 | 0.0621 / 0.0082 |
| turn (15) | 1.2820 / 0.0271 | 1.2749 / 0.0247 | 0.0447 / 0.0050 |

PPO изменил веса на 4–7 %, bias — на 30–40 %; `plan_gate` остался закрытым: sigmoid `0.12746`
против `0.12735` у ep6. То есть PPO продавливал residual через закрытый вентиль, а не открывал его.

### 1.4 Длины обучающих чанков

- BC/DAgger: `SequentialMatchLoader(seg_len=DM.seg_len)` → **T = 32**; при `match_first` в начале
  чанка валидных шагов 31, то есть на чанк приходится **3** обновления `W_cold` при C=8.
- PPO: окна `batch_tensors(..., L=cfg.seg_len)` → **L = 32**; rollout `horizon=256` = 8 окон на env.

Итог: `C = 8` кратен T и T = 32 ≥ 2C = 16 — конфигурация из спека корректна.

## 2. Реализация v6

Новый модуль `src/doomagent/dm/fastloop_v6.py` (v5-классы не тронуты, кроме фикса `zero_plan`):

- **L1 `TemporalWindowL1`** — кольцевой буфер `(B, 4, 512)` из `feat.detach()`; при `first=1` все
  четыре слота заполняются `f_t`; кодирование `LayerNorm → Linear(512,64) → flatten → Linear(256,64)
  → LayerNorm → SiLU`; `l1_motion` пишется в diag.
- **L2 `W_hot` 64×64, FP32:** обновление каждый валидный шаг, `alpha_hot ∈ [0.85, 0.96]`
  (старт 0.905), `eta_hot` старт 0.299, Huber δ=1, якорь к `W0_hot`; сброс при каждом `first=1`.
- **L3 `W_cold` 128×128, FP32:** чанк `C=8` валидных шагов, `M_buf = Σ eta_cold·e⊗k`,
  Titans-momentum `S = βS + M_buf/C`, `beta ∈ [0.5, 0.9]` (старт 0.7), `alpha_step ∈ [0.995,
  0.9995]` (старт 0.99725), `W_cold ← α_chunk W_cold + (1−α_chunk) W0_cold + S`; сброс только по
  `match_first`; респавн обнуляет `S`, `M_buf`, счётчик и маскирует шаг телепорта.
- **`LoopedDualMemoryPlanner`:** 8 ветвей, 4 головы, `d_plan = 128`, K итераций; на каждой итерации
  два запроса (`q_cold` 128, `q_hot` 64) и два чтения матриц с `w_rms.clamp_min(1e-2)`;
  слияние `[X, X0, r_hot, r_cold]` одним блоком; обновление ветвей фиксированными
  лог-разнесёнными EMA-скоростями `a ∈ [0.25, 1]` и RMSNorm без обучаемого гейна.
  В BC K случайный 2..5 с градиентом через последние 2 итерации, в PPO/eval — фиксированный.
- **Выход:** `plan_vec → plan_gate → plan_nav_head` только к `move/turn`; `fire/weapon`
  архитектурно изолированы; в планировщик идёт только `log1p(surprise.clamp_min(0))`.
- **System 1** сохраняет имена и формы v5 (`body/fc/gru/head/aux/ego`); warm start из v5
  печатает загруженные группы, например `body 6/6, fc 2/2, gru 6/6, head 2/2, aux 2/2`.

**Отличие от спека (осознанное):** в упакованном состоянии вместо `prev_k_hot/prev_k_cold`
лежит `frame_buf`. Ключ первого шага следующего окна должен использовать действие, исполненное
на последнем шаге предыдущего окна; оно становится известно только при следующем вызове. Буфер
даёт `f_{t−1}`, из него детерминированно пересчитывается `l1_{t−1}`, и ключ строится ровно как в v5:
`k = proj([LN(f_{t−1}), l1_{t−1}, a_{t−1}])`. Поэтому пошаговый и чанковый проходы совпадают.

Состояние: `state_size = 55 809` float32 на env — `h` 512, буфер 2048, `W_hot` 4096,
`W_cold`/`S`/`M_buf` по 16 384, счётчик 1. Параметров 32.70 M (32.60 M обучаемых):
`fc` 30.67, `gru` 0.82, `mem` 0.24, `fwd` 0.22, `planner` 0.22, `spatial` 0.18, `aux` 0.13,
`body` 0.08, `proj_z` 0.07, `l1` 0.05, `head` 0.014, `proj_l1` 0.008, `plan_nav_head` 0.003.

Интеграция:

- `model.py`: `net_from_state` узнаёт v6 по `mem.W0_hot`; `init_from` для v6 из v5 делает warm start
  System 1, для v6→v6 грузит все совпавшие ключи.
- `train.py`: `--fastloop-v6` (и автоопределение по v6-чекпоинту), сохраняется в `config.json`;
  `fl_sums` читает `mem.W0_hot`/`proj_k_hot`.
- `dm_ppo.py`: `--fastloop-v6`; `plan_gate` вынесен в отдельную группу Adam с
  `--plan-gate-lr-mult` (по умолчанию 50), schedule масштабирует все группы через `lr_mult`;
  старый `state.pt` с одной группой не роняет resume — Adam-моменты сбрасываются с сообщением.
- `dm_eval.py`/`DMAgent`/`DMChooser`: `--freeze-hot`, `--freeze-cold`, `--zero-l1`;
  `--freeze-memory` по-прежнему выключает обе памяти; `--zero-plan` исправлен.
- Diag в BC/PPO: `alpha_hot, eta_hot, w_hot_norm, ttt_hot, alpha_cold, eta_cold, beta_cold,
  w_cold_norm, s_cold_norm, ttt_cold, cold_updates, l1_motion, plan_std, plan_gate_sigmoid`.

## 3. Тесты

`pytest tests` — **583 passed** за 3:54 (было 571); `tests/dm` — 459 passed. Новый файл
`tests/dm/test_fastloop_v6.py` — 12 тестов:

- шаг-в-шаг (T=1×40) против чанков (T=40 и 2×20) с респавном на шаге 17 и новым матчем на 29:
  логиты и все части состояния < 1e-5 (фактически ~4e-8 и 3e-8, состояние ~2e-7);
- жизненный цикл: респавн сбрасывает `W_hot`, `S`, `M_buf`, счётчик и сохраняет `W_cold`;
  новый матч сбрасывает и `W_cold`; L1 после респавна — четыре копии кадра; `--zero-l1`;
- градиенты: `ttt_loss` не доходит до CNN/fc, но учит `W0_hot/W0_cold/proj_k/gates`;
  `fire/weapon` не трогают System 2; `plan_nav_head` не трогает CNN/fc; move/turn учат обе системы;
- абляции: `--zero-plan` точно равен reflex (с bias), `--freeze-hot/--freeze-cold` держат
  соответствующую матрицу в `W0`;
- `plan_gate` в отдельной группе с `lr * 50` после schedule;
- 1050 синтетических шагов с респавнами и пересветами: нет NaN/Inf, `alpha_hot ∈ [0.85, 0.96]`,
  `alpha_cold ∈ [0.995, 0.9995]`, нормы не взрываются;
- save/load и warm start из реального v5 ep6.

## 4. Smoke-бенчмарк (RTX 3060 Ti 8 ГБ)

PPO: 1024 шага, 8 env, horizon 32, K=6, старт — warm start System 1 из `runs/dm/fastloop_bc_v5_ep6.pt`,
база MAP02, `warmup=0`, без prior/demo/kickstart, скрыто через `run_hidden.py`.

| шаг | FPS | collect_s | update_s | VRAM alloc |
|---:|---:|---:|---:|---:|
| 256 | 35.9 | 3.67 | 3.46 | 1.803 ГБ |
| 512 | 46.7 | 2.48 | 1.34 | 1.803 ГБ |
| 768 | 52.7 | 2.21 | 1.41 | 1.803 ГБ |
| 1024 | 55.6 | 2.25 | 1.58 | 1.803 ГБ |

- средний FPS по апдейтам **47.8**; сбор 256 env-шагов — 2.2–3.7 с (~70–116 шагов/с);
- peak VRAM по `nvidia-smi` — **2905 МиБ** (включая контекст CUDA); пик RSS всего дерева
  процессов (python + 8 vizdoom) — **3.63 ГБ**;
- NaN/Inf нет, VRAM по шагам не растёт; процесс завершился штатно. `state.pt` (376 МБ) удалён
  после извлечения чекпоинта, оставлен `runs/dm/v6_ppo_smoke.pt` (124 МБ).

Диагностический матч MAP01 (seed 50000, K=6, чекпоинт smoke):

- frags 1, shots 38, damage 95, stuck 15.1 %;
- `ttt_hot` mean 0.005, `ttt_cold` 0.003; `w_hot_norm` 1.26–1.48, `w_cold_norm` 2.54–2.74,
  `s_cold_norm ≤ 0.15`; `alpha_hot` 0.905, `alpha_cold` 0.997, `eta_cold` 0.100,
  `beta_cold` 0.700; `cold_updates` 0.123/шаг (≈1/8); `l1_motion` mean 19.1;
  `plan_gate_sigmoid` 0.119, `plan_std` 0.119. JSON — `runs/dm/v6_diag_map01.json` (gitignored).

## 5. Чего не делали и риски

- Полных BC/PPO-прогонов **не запускали** — ждём решения: v6 с нуля через BC или warm start
  System 1 из v5 ep6 + короткий адаптационный BC/PPO.
- `plan_gate_lr_mult=50` проверен только тестом и smoke; поведение на 100k+ шагах не измерено.
- Online-`W_t` в v5 на MAP02 почти не влиял на политику (frozen ≈ baseline); есть риск, что и
  у v6 горячая/холодная память окажется инертной — это покажет первый BC/PPO с honest-абляциями.
- `--zero-plan` теперь честный, поэтому старые v5 zero-plan числа нельзя сравнивать с новыми.
