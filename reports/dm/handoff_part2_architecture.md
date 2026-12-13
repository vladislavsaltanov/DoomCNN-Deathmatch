# Часть 2. Текущая архитектура (инвентаризация по коду, деплой step_00602k + escape)

> Источник истины — код в рабочем дереве на момент написания. Каждое структурное утверждение снабжено
> ссылкой `file:line` (приближённой). Проверено чтением: `src/doomagent/dm/corticalloop.py` (2163 строки),
> `proximity.py`, `model.py`, `agent.py`, `rlenv.py`, `evaluate.py`, `ppo.py`, `config.py`, `actions.py`,
> `corticalloop_s3.py` (Stage3 loss), `scripts/dm/train_triloop_bc.py`, `dm_ppo.py`,
> `eval_corticalloop_live.py`, плюс проба весов фактических чекпоинтов (torch.load, нормы тензоров).
> Деплой-база: `runs/dm/triloop_ppo/step_00602k.pt` (файл от 13.12.2026 07:53) + onboard escape в `DMAgent`.
> Пометки «не проверено» — там, где вывод сделан по коду/логам без запуска.

## 0. Карта системы одним взглядом

```
frames (B,T,4,240,320) uint8 ─┬─ ImpalaBackbone (только ПОСЛЕДНИЙ кадр) → F_s3 (96,30,40), Z0 (96,6,8)
                              │     └─ SpatialL1 (motion contrast, FIFO-3) → M0 (32,6,8)
                              │     └─ [Z0,M0] → u_nav (24·6·8) ⊕ AimStrip(F_s3) (480) → vis_proj → 384
                              │     └─ + prev_action one-hot proj + vec proj → GatedCausalSWA(W=16) → h_s1 (384)
                              │           └─ head_move / head_turn / head_fire / head_weapon (Invariant 3)
                              └─ ProximityEncoder (только ПОСЛЕДНИЙ кадр) → depth/conf (16 bearings)
                                    └─ prox_tokenize → 16 токенов ×128
Z0.detach(), M0.detach() ──→ System 2 (DualSpatialMemory ×2 + BidirectionalCorticalLoop, fuse=True):
    ветка V (FiLM + vision tokens, память mem) ── rv ─┐
    ветка P (prox tokens, без FiLM, память mem_p) ── rp ─┼─ H3: fused0=(rv+rp+rs)/3 + MLP ─→ 3-й проход
    state-head rs (ошибки памятей + stk_feat) ──────────┘   (оба набора токенов, обе памяти) → p_pre (128)
decode: move/turn = S1 heads + w_nav·p_pre (+ route_proj(…)=0) (+ trk residual) (+ aim_res(p_pre) на turn)
        fire/weapon = ТОЛЬКО h_s1
```

## 1. Сенсоры / входы

- **Кадр**: grayscale 240×320 (`config.py:20-21`, render 640×480 отдельно), `stack=4` (`config.py:19`), `frame_skip=4` тика (`config.py:18`). Вход сети — стек из 4 кадров, но тракты берут **только последний**: backbone `frames[:, -in_channels:]` с `in_channels=1` (`corticalloop.py:259`; проба чекпоинта: `backbone.conv1.weight` вход=1), proximity явно `frames[:, :, -1]` (`corticalloop.py:1795`). Ранние кадры стека для CorticalLoop фактически не используются (в отличие от legacy `DMNet`, который свёртывает весь стек: `model.py:81-84`). История движения вместо стека даётся через L1-cache и SWA-cache в состоянии.
- **Vec=22**: `VEC_DIM = 3 + 7 + 2·6 = 22` (`actions.py:24`): [health/100, armor/200, ammo(текущее оружие)/max, weapon one-hot ×7, owned slots 2–7 ×6, ammo/max по слотам ×6] (`actions.py:40-56`). Проба записи `data/dm/r0/ep_base_30000.npz`: `vec (1049,22) float32` — сходится.
- **Prev-action**: one-hot по всем 4 головам (`N_LOGITS=26`: move9+turn15+fire2+weapon2, `actions.py:17-18`), зануляется на `life_reset` (`corticalloop.py:1414-1418`, в памяти — `1502-1504`). В инференсе это **исполненное** действие (см. escape, §8).
- Действия: move 9 (stay/fwd/back/strafe/fwd-diag/back-diag), turn 15 величин ±{0,1,3,5,10,20,30,40}° (`actions.py:11-15`). Выходы policy — 4 независимые категориальные головы.

## 2. Тракт System 1 (vision + reactive heads)

Конструктор: `CorticalLoop.__init__` (`corticalloop.py:1216-1293`), проход `_encode_s1` (`1389-1440`).

- **ImpalaBackbone** (`219-263`): conv3x3 s2 → pool → GNResBlock(32) → conv → pool → GNResBlock(64) → conv → GNResBlock(96). Выходы: `F_s3 (96,30,40)` и `Z0 (96,6,8)` через fixed max+avg grid pools 5×5 (48+48) + coord-каналы (x,y ∈[-1,1], буфер `coord_xy`) → 1×1 conv 194→96 + GN + SiLU (`248-255`). Никаких AdaptivePool (детерминизм backward).
- **SpatialL1** (`266-306`): проекция Z0 96→24 (1×1+GN4), FIFO-кэш длины 3 в состоянии (`l1_cache (B,3,24,6,8)`, `l1_valid`), дельты Δ1 и Δ3 с reset-aware клампингом индексов → conv 48→32 + GN8 → `M0 (32,6,8)`. Кэш обновляется `.detach()` (`304`).
- **u_nav**: `[Z0,M0]` concat 128ch → 1×1 conv→24 + GN4 → flatten `24·6·8=1152` (`1219-1220`, `1407-1408`).
- **AimStrip**: MaxPool (10,2) по F_s3 30×40→3×20, conv 96→8 + GN4 → `8·3·20=480` (`309-321`, `1221`). Ядро пула в чекпоинте определяется эвристикой по ширине `vis_proj.0.weight` (`model.py:422`): >1700 → (10,1), иначе (10,2); у всех текущих чекпоинтов вход 1632=1152+480 → (10,2) (проба step_00602k).
- **vis_proj**: Linear(1632→384)+LayerNorm+SiLU (`1223-1224`), плюс `prev_act_proj` (26→384, без bias) и `vec_proj` (22→384, без bias) суммируются в `e_s1` (`1423`).
- **GatedCausalSWA** (`324-423`): один слой, d=384, 6 голов ×64, окно W=16 (префикс-кэш 15 в состоянии), QK-RMSNorm, RoPE в fp64 (θ=100), детерминированное SDPA с маской окна+эпизодов, гейт `sigmoid(w_g)` (bias ноль-инит → гейт 0.5 на старте), `w_o` **zero-init** (`347`) → `h_s1 = e_s1 + o` (`409`), т.е. на инициализации тождество. Позиции считаются от последнего `life_reset` (`380-388`). Кэш K/V/ep_id — в `CorticalLoopState` (`81-85`).
- **Головы**: `head_move` (384→9), `head_turn` (384+32→15, вход — эмбеддинг выбранного move, `1266-1268`), `head_fire` (384→2), `head_weapon` (384→2) (`1269-1270`). Aux-головы `aux` (→сумма AUX_SIZES) и `aux_chunk` (→4·24) — только тренировочные (`1290-1293`).

**Когда заморожен.** `freeze_system1()` (`1309-1319`) замораживает 16 групп: backbone, l1, u_nav_conv/norm, aim_strip, vis_proj, prev_act_proj, vec_proj, swa, все 4 боевые головы+move_embed, aux, proximity. Режимы: (а) Stage-A BC (`train_triloop_bc.py:144-146`) — S1+proximity заморожены, обучаются loop/memory/tokenizer/heads (лог: trainable 1.43M при init-from-full); (б) triloop PPO (`runs/dm/triloop_ppo/config.json`: `"freeze_system1": true`) — лог запуска «froze 16 groups; trainable 1064280/3236854»; (в) H2-обучение самого S1 (`train_h2_vision.py:21-31`) — наоборот, `requires_grad` только у префиксов S1 (backbone…aux, список из 15 префиксов). Отдельно tracker-stage-2 (`freeze_parent`, `ppo.py:826-830,905-910`): обучаются только `trk_res`+`value_head`, взаимоисключающе с freeze_system1.

## 3. Proximity-тракт (H1)

`ProximityEncoder` (`proximity.py:179-202`), отдельный маленький энкодер от того же последнего кадра (1 канал):

- 3 conv-блока: 1→32 (k7,s2) → 64 (k5,s2) → 128 (k3,s2), BatchNorm+ReLU; затем `adaptive_avg_pool2d((8,40))` → **угловое** перевзвешивание по колонкам матрицей `bearing_pool (16,40)` (`191-198`): `bearing_pool_matrix` (`27-39`) выравнивает колонки свёртки по равным **углам** (не пикселям), строки симметричны под mirror-augmentation. Выход: `feat` Linear(128·8→128), `head` Linear(128→2): `depth = clamp(softplus(o0)·64, 1, 1024)`, `conf_logit=o1` (`201-202`).
- 16 bearings на 90° FOV, шаг 5.625°, `MAX_D=1024` map units (`13-15`), офсеты лев→прав (`21-24`).
- **Калибровочные константы** стандартизации log-глубины: `PROX_LOG_MEAN=5.5070`, `PROX_LOG_STD=0.9196` (`17-18`; продублированы буферами модели `prox_log_mean/std`, `corticalloop.py:1249-1250`).
- Лейблы при записи: рейкаст по `walls_from_sectors` от привилегированной позы, только стены (`42-56`) — спрайты лейблы не окклюдируют.
- Обучение H1 (`scripts/dm/train_h1_proximity.py`): L1 на дистанции (hit rays) + BCE confidence + repeatability self-consistency loss; энкодер целиком, AdamW (`226`). Чекпоинт `runs/dm/h1_proximity/last.pt` (26 тензоров, 1.05 MB) грузится **строго** в `model.proximity` при сборке triloop (`train_triloop_bc.py:138`). В BC/PPO proximity заморожен (§2).
- Токенизация в модель (`prox_tokenize`, `1295-1307`): фичи на bearing = [стандартизованный log-depth, sigmoid(conf), cos(offset), sin(offset)] (4) → shared MLP `prox_in` 4→64 → `prox_out` 64→128 + обучаемый `prox_bearing_emb (1,16,128)`. Shared по bearing → горизонтальный флип точен.

## 4. System 2: BidirectionalCorticalLoop в обоих режимах

Общие элементы (`625-749`): 8 слотов ×128; инициализация слотов `w_init([mean(Z0)=96, e_hot=64, e_cold=128]) + e_slot` (ортогональная, gain 0.25); FiLM-шаг на канвасе 6×8 (`film_proj` zero-init `653-654`, `canvas_res` — tied GNResBlock(96), `alpha_z=0.25` поканально); конкурентное slot cross-attention 8→48 токенов (4 головы ×32, QK-norm, микс `0.98·softmax + 0.02/8` по слотам, `784-788`); per-slot memory recall (`mem_q_hot/cold` нормированные запросы × W^T, `789-796`); пре-норм резидуалы с отдельными LayerScale α=0.25 (`alpha_vis/mem/2/3`, `677-680`): vis+mem → slot self-attention (`751-759`) → SwiGLU(384) (`885-887`); выход — 1-query AttnPool по 8 слотам → RMSNorm → `readout_proj` (`711-714`, `_pool` `804-806`). Токены зрения: `tok_conv` по concat[norm_z(Z), M0, coords] 130→128 ch (`661`, `977`). Контрактивные режимы (ms_ccl/edc/delib, `716-749`) в деплое **выключены** (`contractive_mode='none'` определяется по отсутствию ключей, `model.py:423-426`; eval дополнительно ассертит `rms_rescale is False`, `eval_corticalloop_live.py:92`).

### 4a. Legacy sequential (`fuse=False`, `forward` `889-1134`)

- K итераций (по умолчанию `num_loops=4`; при `prox_tokens is not None` принудительно K=3, `917`).
- Если задан prox и `fuse=False`: проход 1 — vision-токены, проход 2 — **только prox** (или все проходы при `prox_all_passes`), проход 3 — concat vision+prox (`978-985`). FiLM-карта на проходе 2 берётся от vision-логитов прохода 1 (`1059-1061`).
- `pass_coefs` масштабируют инкремент каждого прохода (`1031-1033`).
- **Статус в деплое: мёртв для triloop.** У triloop `fuse=True` всегда (`1235`), и при наличии prox-токенов `_encode_s2` уходит в ветки (§4b). Sequential-маршрут достижим только прямым вызовом `loop.forward` на `fuse=False` модели (старые пробы). Токен-фьюжн удалён явно: `_fuse_attn` бросает RuntimeError (`761-762`).

### 4b. TRILOOP branch mode (`fuse=True`, `_forward_branches` `808-883`)

Маршрутизация из `_encode_s2` (`1541-1602`): при `loop_variant='triloop'` и заданных prox-токенах — всегда ветки. Принципы «независимости веток» — уровне данных/памяти; **веса слотов/FiLM/attention/FFN общие** (`w_init`, `film_*`, `vis_*`, `mem_*`, `sa_*`, `ffn_*` одни на обе ветки), разделены только: инициализация (`prox_init_proj`), readout-головы (`vision_readout`/`prox_readout`), памяти и дескрипторы.

- **Vision-ветка** (1 итерация): init из `[mean(Z0_det), e_hot(mem), e_cold(mem)]`; ручной FiLM-шаг с равномерной картой слотов (`831-837`); `_iter_once(do_film=False)` по vision-токенов от уже отфильтрованного Z (`838-839`); `rv = vision_readout(pool(x_v))` (`840`).
- **Prox-ветка** (1 итерация, **без FiLM**): init из `[prox_init_proj(mean(prox_tokens)), e_hot(mem_p), e_cold(mem_p)]` (`842-844`); `_iter_once` только по 16 prox-токенам, память P; `rp = prox_readout(pool(x_p))` (`845-847`). Никакого vision-derived init — независимость по построению.
- **State-голова и H3**: `rs = fuse_state_proj([e_hot_v, e_cold_v, e_hot_p, e_cold_p, stk_feat])` — вход 2·(64+128)+1=**385** (`704`, `864-865`); `fused0 = (rv+rp+rs)/3 + h3_out(SiLU(h3_in([rv,rp,rs])))`, `h3_out` zero-init (`706-709`, `866`) — на старте чистого обучения H3 ≡ среднему трёх.
- **Третий проход** (если не `third_off`): общий, инициализируется из `fused0 + e_slot`, ручной FiLM (`872-877`), токены = vision+prox concat, памяти = **обе** (recall суммируется `r_h/r_c` по списку, `_iter_once:793-796`), `p_pre = readout_proj(pool(x_t))` (`878-882`).
- **pass_coefs**: обучаемый вектор `[0.3, 0.6, 1.0]` (`1248`) применяется как `coef` в `_iter_once` каждой ветки/третьего прохода (`800-801`) — **только если `gates_off=False`** (`1599`). ⚠️ Расхождение train/eval см. §7.
- **branch_dropout** (только train): `_branch_drop_p` выставляется из `model.branch_drop_p` (`1588`; дефолт обучения 0.25, `train_triloop_bc.py:105,143`): per-row случайно зануляет одну из веток до H3 (`854-860`), маски сохраняются в `_last_branch_mask` для walk-loss.
- **Абляции**: `branch_off='vision'|'prox'` зануляет readout ветки (`850-853`; в `_encode_s2` также `prox_all_passes→branch_off='vision'`, `1541`); `third_off` — пропуск 3-го прохода, `p_pre=fused0` (`867-869`); `gates_off` — `pass_coefs=None` (§7). Все три пробрасываются DMAgent/DMChooser (§8) и есть в eval `MODES` (`eval_corticalloop_live.py:29-30`: `prox_off`, `vision_off`, `pass3_off`, `gates_off`).
- **collect_readouts / last_p_pre_all**: в веточном пути `loop._last_triloop_readouts = stack([rv, rp, p_pre])` (или `[rv,rp,fused0]` при third_off) (`868`, `882`); `_encode_s2` кладёт его в `model.last_p_pre_all (B,T,3,128)` (`1649-1650`). На этом живут walk-heads в BC (§9). В legacy-пути `collect_readouts` собирает pooled по глубинам (`940`, `1062-1069`), и `last_p_pre_all` строится из них (`1651-1654`); в ветках `_last_pooled_all` принудительно None (`815`).

## 5. Память: DualSpatialMemory ×2

Класс `426-622`. Два экземпляра: `mem` (vision) и `mem_p` (prox, создаётся только в triloop, `1242`); у prox свой дескриптор: `prox_desc(Linear(256→128))` от `[mean, std]` prox-токенов конкатенируется с `mem_p.act_emb(prev_action)` (`1546-1548`) — структура та же (128 quad + 32 action = 160).

- **Дескриптор** `u_t` (`469-474`): `[Z0_det, M0_det]` (128 ch, строго detach — изоляция S1) → conv1×1→16 → avgpool (3,2) → flatten 128; плюс `act_emb` prev-action 26→32 (без bias). Итого 160.
- **Hot** (64×64, per-tick TTT): ключи `proj_k_hot` нормированы; значения — **замороженные ортогональные** проекции `proj_v_hot` от detached u (`451-456`, `499-500`); гейты α∈[0.95,0.985], η∈(0,0.5] от линейных голов с zero-init весов (bias η_hot=+0.4 ⇒ старт η≈0.2) (`458-467`, `502-503`). Цикл read→error→update: `pred=W·k`, `e=clamp(v−pred,±1)`, `W ← αW + (1−α)W0 + η·e⊗k` (`571`), при `life_reset` W:=W0, при `freeze_hot` W≡W0 (`542-551`).
- **Cold** (128×128, chunked C=8): ошибки аккумулируются в буфер `m_cold` каждый тик; каждые C=8 шагов — консолидация: `s ← β·s+(1−β)·(m/C)`, `W ← α_c·W + (1−α_c)·W0 + s`, буферы сброс (`574-588`). Гейты α_c∈[0.960,0.996], η_c∈(0, η_max=0.15] (bias −1.4), β∈[0.5,0.9] (`460-462`, `504-506`). W_cold **не сбрасывается респауном**, только новым матчем (`543`); `s_cold/m_cold/cnt` — на life_reset (`544-546`).
- **TTT-loss**: Huber(δ=1) между пред и v по hot и cold, среднее (`592-597`) → `0.5·(hot+cold)`. В triloop `last_ttt_loss = ttt + ttt_p` (`1555`).
- **Состояние** (`CorticalLoopState`, `76-103`): `w_hot/w_cold/s_cold/m_cold/cnt` + prox-копия `*_p` + tracker-поля + stuck-поля. Plumbing полный: `detach/clone/copy_from_/max_abs_diff` (`105-200`), `init_state` (`1321-1354`), обе конструкции next_state (`1699-1723`, `1814-1838`) раскладывают `mem_st` кортеж (vision 5 + prox 5 + stuck 4). Reset-семантика: `_resolve_resets` (`1357-1387`): match_first ⇒ life_reset+is_new_match (W_cold сброс); respawn ⇒ только life_reset.
- ⚠️ Дыра plumbing'а: `encode_s1` (оффлайн-кэширование S1) строит next_state **без** prox/stuck полей (`1463-1478`) — там они None; для S1-кэша безразлично, но при продолжении из такого состояния triloop-путь требует prox (иначе RuntimeError, `1561-1562`).

## 6. Stuck-счётчик: v1 vs v2 — КРИТИЧНОЕ расхождение

**Что в коде сейчас (v2)** (`1556-1587`): сигнал — EMA(α=0.25) от `log(depth)` по 16 bearings (`prox_depth` предсказанная энкодером глубина), кольцо истории EMA длиной 17 (`stk_ring`), `delta = ||EMA_new − ring[0]||` (норма по 16 bearing'ам). `blocked = (prev_move≠stay) & (delta < stk_eps) & ~reset`; `progress = delta ≥ stk_eps`; счётчик `stk_cnt` растёт на blocked, сбрасывается только после **3 подряд** progress-шагов или life_reset (anti-hacking: stay не сбрасывает); фича в H3: `clamp(log1p(cnt)/4.159, 0, 1)`. Поля состояния: `stk_ema (B,16)`, `stk_ring (B,17,16)`, `stk_cnt`, `stk_prog` (`100-103`, `1350-1353`). Комментарий кода: «v1 z0-mean delta was blinded on MAP23» (`1558-1559`). Порог по умолчанию в буфере: **`stk_eps=0.70`** (`705`, калибровка «p95-moving», коммит aecfb72 от 13.12.2026 18:38).

**Чем измерялся step_00602k (v1)**: коммит a2ecc1d (12.12 22:55) — `delta = ||zm_t − prev_zm||`, где zm — channel-mean Z0 (48-мер); состояние `stk_prev_zm`. step_00602k записан 13.12 07:53 — **до** v2-коммита, т.е. обучался и (в исходных замерах) ездил на v1-сигнале. Проба чекпоинта: буфер **`loop.stk_eps = 0.45`** во всех снапшотах `triloop_ppo/step_*.pt`, `best.pt`, `latest.pt` (не 0.05 — дефолт v1-кода — и не 0.70): значение выставлено при BC-сборке через `--stk-eps 0.45` (`train_triloop_bc.py:108,139-141`; лог dagger-BC: «stk_eps set to 0.45»). Последняя колонка `fuse_state_proj.weight` (385-я, та, что умножает stk_feat) ненулевая: норма 0.1999 у step_00602k (проба) — фича реально использовалась сетью.

**Следствия (важно для любого воспроизведения):**
1. Загрузка step_00602k **нынешним кодом** молча меняет семантику сигнала: delta считается по prox-EMA, а порог берётся из чекпоинта (**0.45**, не калиброванные для v2 0.70) — шкалы несопоставимы (48-dim zm-норма vs 16-dim log-depth EMA-норма). Нейросеть видит фичу, распределённую не так, как при обучении.
2. Три разных дефолта порога сосуществуют: кодовый буфер 0.70 (`705`); shim при отсутствии ключа в чекпоинте — **0.05** (`model.py:485`, дублировано в `agent.py:215`) — это v1-масштаб, для v2 по смыслу неверен; чекпоинтное значение 0.45 у всех triloop-PPO файлов.
3. Eval-скрипт умеет явный оверрайд `--stk-eps` (`eval_corticalloop_live.py:208`, применяется подменой буфера в state перед DMChooser, `94-97`) — без него замеры на текущем коде не воспроизводят v1-условия step_00602k.
4. Escape (§8) читает тот же `stk_cnt` — его поведение при v2-сигнале на v1-обученных весах **не калибровано** ничем, кроме порога `--escape-thr`/`--stk-eps` вручную.

## 7. Декод: w_nav, route, tracker, aim_res

`decode_logits` (`1978-2030`):
- База: `head_move(h_s1)`; если не `zero_plan` и есть p_pre: `delta = w_nav(p_pre)` (128→24, без bias, **zero-init** `1237-1238`; проба: норма веса у step_00602k — 2.96) делится на move-дельту (9) и turn-дельту (15) (`1991-1992`).
- Turn-голова читает `[h_s1, move_embed(argmax move)]` (или teacher-forced `move_actions` при обучении, `2016-2017`), затем +turn-дельта.
- **Combat isolation invariant**: `head_fire/head_weapon` — строго от h_s1, p_pre не видят (`2027-2029`; также докстрока файла `corticalloop.py:7`). Градиент System2 в S1 дополнительно отрезан детчем Z0/M0 (`1790-1791`).
- **Route (R1)**: головы `route_head_dir` (128→16), `route_head_dist` (128→4), эмбеддинги 32+16, `route_proj` 48→9 **zero-init** (`1257-1263`). В декоде: soft-эмбеддинги от softmax-предсказаний сдвигают **только move** (`2008-2012`), turn не тронут («aim-kill lesson», `1255-1256`). Присутствует в коде, но **деплой-чекпоинт step_00602k её не содержит** (проба: ключей `route_*` нет) → при загрузке головы свежие случайные, а `route_proj=0` ⇒ сдвиг тождественно 0, механизм инертен. Более того, проба `runs/dm/triloop_bc/last.pt` и `last_r1.pt` (R1-обучение, `route_w=1.0`): **норма `route_proj.weight = 0.0`** в обоих, при обученных головах (норма `route_head_dir.weight`=2.27) — потому что BC-лосс (`compute_stage3_loss`) route_proj не использует (градит только route_logits через `--route-w`, `train_triloop_bc.py:215-226`), декодирующий сдвиг нигде не обучался. R1 decode-conditioning мёртв везде, где проверено.
- **Tracker** (`tracker_delta` `1925-1972`): вход `[p_pre(128), Δzm(48), prev-nav-onehot(24)]`=200; EMA-банк с decay 0.85/0.95/0.99 → 600; `trk_head` → 128 → disp/stuck/bot; residual `trk_res(h)·sigmoid(stuck)·(1−sigmoid(bot))·trk_scale` (гейт detachнут, `trk_res` zero-init `1282-1284`). При `tracker_on=False` ранний выход, состояние пробрасывается нетронутым (`1939-1940`). В декоде прибавляется к move и turn (`2013-2023`).
- **aim_res**: Linear(128→15) zero-init (`1286-1288`), прибавляется к turn при `aim_on` (`2024-2025`).
- ⚠️ **Секретно-активные механизмы**: `tracker_on`/`aim_on` при загрузке определяются **наличием ключей** в чекпоинте (`net_from_state`, `model.py:430-431`), а модули `trk_*`/`aim_res.*` зарегистрированы **всегда** (`1278-1288`). BC пишет сырой `state_dict` (`train_triloop_bc.py:247-248`) — включая zero-init trk/aim, — и `save_model` (который их стрипит при выключенных флагах, `model.py:359-366`) в triloop-пути не задействован. Проба: у `step_00000k.pt` (PPO-init) нормы `trk_res=0.0`, `aim_res=0.0`; у `step_00602k.pt` — 0.1074 и 0.0526 (ненулевые): в PPO они обучались (PPO-декод идёт через те же пути), и в деплое tracker-residual и aim-turn-residual **реально активны** и влияют на move/turn. Воспроизведение «чистого» BC-поведения без них требует явного изменения флагов, что из чекпоинта не видно.
- ⚠️ **pass_coefs/gates_off train-vs-eval**: конструктор по умолчанию `gates_off=True` («static gates harmful → off permanently», `1167`) — обучение BC и PPO поэтому шло **без** pass_coefs (норма задействованного вектора в чекпоинтах тождественно `[0.3, 0.6, 1.0]` — проба всех step_*). Но `DMAgent`/`DMChooser` по умолчанию `gates_off=False` (`agent.py:35`, `182`) и **безусловно** ставят атрибут на модель (`47-50`), поэтому любой eval через DMChooser в базовом режиме запускает ветки **с** pass_coefs `[0.3,0.6,1.0]` (затухание инкрементов проходов 1–2). Ablation-режим `gates_off` в eval (`eval_corticalloop_live.py:30`) — единственный способ вернуть обучающее условие. Это расхождение стоит держать в голове при сравнении любых цифр «step_00602k».
- `decode_all_turn_logits_step` (`2032-2075`, путь для CPU-сэмплинга/PPO-графа) route-conditioning **не содержит** (нет route_proj прибавки) — расхождение с `decode_logits`; для step_00602k безразлично (route=0), для R1-чекпоинтов — нет.

## 8. DMAgent escape и DMChooser plumbing

`DMAgent` (`agent.py:28-171`), `act()` (`130-161`):
- **Latch до шага**: смотря на `stk_cnt` из **предыдущего** состояния `self.h` (после прошлого `_step`): если `cnt ≥ escape_thr` (дефолт 8) **и** в последних 16 исполненных действиях не было fire (`a[2]>0` — вето) → `_esc_latched=True`, `_esc_hold=0`; пока latched, `_esc_hold++`, unlatch при `cnt==0` или `_esc_hold≥64` (`137-146`). Сброс всего escape-состояния — только в `reset()` (`68-76`, rng seeded 777); смерти внутри матча latch не сбрасывают (в `_step` ветки `84-91` его не трогают) — флаг: поведение на респауне формально не специфицировано кодом.
- **Подмена**: move := `rng.choice([1..6])` (seeded, не stay и не назад), turn/fire/weapon от сети (`153-154`). Подменённое действие пишется в `_prev_action` (`159-160`) — память и stuck-счётчик видят **исполненное** действие (важно: счётчик блокировки по prev_move следующего шага). `_esc_fires` — скользящее окно 16 (`155-158`).
- ⚠️ Путь `explain()` (`163-171`) escape **не применяет**; DMChooser при `keep_trace` идёт через `explain` (`236-243`) — escape молча выключен в trace-режиме.
- Проброс флагов: конструктор DMAgent ставит на модель через `setattr` при наличии атрибута (`39-50`): num_loops_eval, zero_plan, freeze_*, branch_off, third_off, gates_off и др. DMChooser (`174-260`) хранит их как kwargs (дефолты: `branch_off=None, third_off=False, gates_off=False, escape=False, escape_thr=8`, `177-187`), строит модель в воркере и передаёт в DMAgent (`224-234`). Eval-скрипт: `--escape/--escape-thr/--stk-eps` (`eval_corticalloop_live.py:207-225`).
- **Train-only seeded noise** в `_encode_s2` (`1526-1540`): при `self.training` и triloop к `z0_adapt` и `prox_tokens` добавляется гауссов шум относительного RMS 1e-3, сид — детерминированная функция (ep_counter-сумма, step_counter-сумма, per-call счётчик `7919·n`). `.item()`-синхронизация — путь несовместим с CUDA-графом (только train). В инференсе шума нет. Отдельно `plan_noise_std` (`1657-1658`) полностью заменяет p_pre шумом — eval-screen контроль, дефолт 0.

## 9. Обучение (краткая фиксация для интерпретации чекпоинтов)

- **TRILOOP BC** (`scripts/dm/train_triloop_bc.py`): кэш triloop (см. §10), S1+proximity заморожены, инициализация — H2-state (strict=False, ассерт «нет unexpected») + H1 строго (`134-138`); при `--init-from-full` — загрузка полного чекпоинта через `load_model` с шимами (`129-132`). Лосс: Stage3 (`corticalloop_s3.py:419-609`, применён с конфигом `plan_var_w=0.1, plan_dc_w=0.1, plan_cov_w=0.02, egomap_w=0.25` — строка `152-154` скрипта): `bc_nav` (CE move+turn от `s1_nav/T(1.5)` с dropout p=0.25 над детчнутым h_s1 + `w_nav(p_pre)`, label smoothing 0.05, веса `sample_weight·valid`, `432-453`) + TTT·0.2 + VICReg var/dc/cov + aux_chunk·0.25 + memory-forcing (fut4/fut16/retro32 quadrant-cos·0.5, stuck-BCE·0.25 pos_weight=10, loop-closure·0.25) + walk-loss по трём readout'ам (`169-188`: BCE egomap8 на каждый проход + hinge `relu(fused − min(branch))`·div_w=0.1, с учётом branch-dropout масок). Опционально: `--stuck-weight` (множитель sample_weight на pos_stuck-шагах, `208-210`), `--stk-eps` (перезапись буфера), `--route-w` (CE dir + 0.5·CE dist по route_logits, `215-226`).
- **TRILOOP PPO** (`runs/dm/triloop_ppo/config.json`): init из исторического `triloop_bc/last.pt`, 1M шагов, `freeze_system1=true`, `cuda_graph=true`, lr 1e-5→·0.3, temp=0.5, prior-KL 0.03→0.02, ttt_w=0.05, `no_map_pose=true`, seg_len=32 (burn-in 8). Веса наград деплоя: frag=1.4, death=−0.2, damage=0.0075, item=0.01, weapon=0.1, stuck=−0.025, explore=0.01, linger=−0.005, territory=−0.015, blind_fire=−0.002, region=0.15, region_stay=−0.01, остальные behavioral-парты 0.0 (в конфиге). Снапшоты каждые ~100k: `step_00000k…step_01001k.pt`, плюс `best.pt`/`latest.pt` (все разные по хэшу — проба MD5). Дефолтные веса в коде — `ppo.py:41-48` (frag=1, stuck=−0.01, остальное shaping 0) и behavioral-веса PPOCfg все 0.0 по умолчанию (`103-116`); деплой переопределён конфигом запуска (`dm_ppo.py:45-51,95-102`: `--reward PART=W`, валидация по PARTS).
- **Reward parts** (`rlenv.py:24-35`): 29 компонент — frag/death/damage/item/weapon/stuck/explore/linger/territory/blind_fire/region/region_stay/dmg_taken/weapon_switch/weak_weapon/medkit_{low,mid,search,high,approach}/chase_{find,kill}/rapid_{hit,kill}/hesitate/osc/turn_smooth/strong_{hit,kill}. Stuck-часть PPO — **evaluator-правило** `moved_less(hist, 17, 32)` (`rlenv.py:227-230`, `495-497`), а не модельный stk_cnt; то же значение идёт в привилегированный вектор критика (`critic_vec`, `246`).

## 10. Совместимость чекпоинтов и инвентарь файлов

**Детект архитектуры** (`net_from_state`, `model.py:418-432`): наличие `swa.w_q.weight` → CorticalLoop; `aim_pool_kernel` по ширине vis_proj; contractive_mode по ключам (`score_head`→delib, `slot_eps`→edc, `gate_proj`→ms_ccl…); `tracker_on`/`aim_on` — по префиксам `trk_`/`aim_res.`; `loop_variant='triloop'` ⟺ есть `proximity.conv.0.weight`. Расширение от plain-v1: общий путь `init_from` срабатывает, если не хватает mode-ключа **или** `trk_head.0.weight`/`aim_res.weight` (`475-480`); Stage1-чекпоинты (без `mem.W0_hot`) грузятся с `zero_plan=True` (`467-471`), разрешены недостающие префиксы: z_adapt/mem/loop/w_nav/value_head/aux(/aux_chunk)/trk_/aim_res (`377`) — `route_*` в allowed **нет**, поэтому чистый pre-R1 чекпоинт без trk/aim через init_from упал бы; спасает то, что triloop-BC-чекпоинты trk/aim содержат всегда.
**Шимы**: (1) `fuse_state_proj` паддинг нулём до ширины 385 при меньшей входной размерности в чекпоинте (`model.py:486-489`; дублировано в DMChooser `agent.py:216-219`) — колонка stk_feat стартует инертной; (2) отсутствие `loop.stk_eps` → 0.05 (см. §6 — v1-масштаб); (3) недостающие **только** `route_*` → `strict=False`, route-головы остаются свежими, `route_proj` ноль (`model.py:490-493`). ⚠️ В DMChooser параллельная логика жёстче: безусловный strict, если недостающее — не только `trk_`/`aim_res.` (`agent.py:220-223`) → сырой state step_00602k напрямую в DMChooser по коду должен упасть на отсутствующих route_* (eval-путь избегает этого, подставляя полный `state_dict` свежепостроенной модели, `eval_corticalloop_live.py:91-97`). Не запускалось — пометка «по коду».
**Проба весов (факт)**: step_00602k/best/latest/step_00000k…01001k — 240 ключей: trk есть, aim есть, route **нет**, proximity+mem_p есть, pass_coefs=[0.3,0.6,1.0] нетронутый, stk_eps=0.45, fuse_state_proj (128,385) с ненулевой последней колонкой. `triloop_bc/last.pt` и `last_r1.pt` — 248 ключей (route добавлен), конфиг обоих в файле: init-from `step_00602k.pt`, `stuck_weight=12`, `stk_eps=0.45`, `route_w=1.0`, lr 1e-4, 3 эпохи (проба). `triloop_bc/smoke2.pt` — 240 ключей, stk_eps=0.05, последняя колонка fuse=0 (шим-путь).
**Файлы runs/**: `runs/dm/h1_proximity/{last,snapshot_ep4}.pt`; `runs/dm/h2_vision/last.pt` (77 ключей, чистый S1 тракт без loop/w_nav/trk — проба); `runs/dm/triloop_bc/{last,last_r1,smoke2}.pt`; `runs/dm/triloop_ppo/{step_00000k…step_01001k (11 файлов), best.pt, latest.pt, state.pt (21.8 MB, resume), config.json, log.jsonl}`; `runs/dm/triloop_ppo_smoke/` — смок этого же запуска. Прочие `runs/dm/*` (corticalloop_s1/s3*, stage4*, ppo_*, fastloop_*) — предыстория других архитектур, к деплою не относятся (не инвентаризировались детально).

## 11. Данные и gate-целостность

**Gate-карты**: live-eval `WADS = {map01, map02, map17, map23, map27, map31}` (`eval_corticalloop_live.py:31-32`); obsidian-манифест: train = 23 карты MAP03…MAP30 (без 05), val_ood = MAP01/17/23/27/31 (`configs/dm/obsidian_dm_v1.json`; map02 — базовая). Eval-дефолт: seeds от 50000, n=24 (`196-197`).

| Актив | Содержимое | Gate-статус |
|---|---|---|
| `data/dm_cache_cl_fp16/` | 584 npz: z0/m0/h_s1 fp16 (проба: (1049,96,6,8)/(32,6,8)/(384,)). Состав: r0 300 + r1 192 + dagger_v1 46 + obs_v4_demo 23×2. Манифест сборки: 538 eps (без obs-демо в счётчике) | r0/r1 — карта map02 (gate); obs/dagger — train-карты |
| `data/dm_cache_triloop_fp16/` | 786 npz = cl-кэш + dagger_triloop 92 + h2_round0 110; дополнительно `prox_depth/prox_conf` (16,) fp16 на эпизод (проба) | как выше; **эпизодов на val_ood-картах (01/17/23/27/31) нет** |
| `data/dm/` (записи) | 858 npz лейблов (actions/executed/vec/first/pose/stats/counters/bot_visible/weapon/enemy_x/items/depth/goal/egomap/… — проба) + парные `.frames.npy`; подкаталоги r0/r1/dagger_v1/dagger_triloop/h2_round0/teacher_ceiling/obs_v4_demo_* | teacher_ceiling (72) — **все на gate-картах**: obs_map01/17/23 ×24 (проба по variant). В кэши triloop/cl не входит |
| `data/dm_h1/` | `labels/` (T,16) float32 на эпизод; `manifest.json`: train 475 / held_ep 25 / held_map 124 / map01 24; `sectors/*.pkl` — дампы геометрии по картам (`dump_h1_sectors.py`: jobs = train+val_ood+base; файлы map01,02,03… присутствуют) | held_map включает teacher_ceiling (gate-карты) — это H1 OOD-замер по дизайну, не обучение triloop |
| `data/dm_route_labels/` | 786 файлов `<ep>.npz.npy` (T,2) int8 [dir16, dist4], зеркалят состав triloop-кэша подиректорийно (проба счётчиков) | как triloop-кэш |
| `data/dagger_r2…r6/` | раунды DAgger legacy-стеков | **не проверено** (содержимое не инспектировалось) |

Ключевые оговорки gate-целостности:
1. **492 из 786 эпизодов triloop-кэша (r0+r1) записаны на gate-карте map02** (base). Эпизодного пересечения с eval нет (eval — живые свежие матчи, seeds 50000+; тренировочные диапазоны сидов по файлам: 30000+/31000+/60000+/64000+/70000+ — проба имён/variant), но «карта map02 как таковая» обучению знакома; OOD-утверждения честны только для 01/17/23/27/31.
2. Held-out сплит triloop-BC — **поэпизодный** (`i%10==9` внутри каждого датасета, `train_triloop_bc.py:123-125`): train и held делят карты; offline-бары BC не являются map-OOD замерами.
3. PPO-обучение идёт на train-картах из obsidian-манифеста (23 карты в `config.json`) с `base_share=0.5`; валидация внутри запуска (`eval_every`) — те же gate-карты, что и финальный eval, но свежие матчи.

## 12. Известные мёртвые/скрытые механизмы

1. **pass_coefs мёртв при обучении, жив при eval**: `gates_off=True` по умолчанию в конструкторе (`corticalloop.py:1167`) глушит `[0.3,0.6,1.0]` в BC/PPO; DMAgent/DMChooser дефолт `gates_off=False` (`agent.py:35,182,47-50`) включает их в любом DMChooser-eval базового режима. Вектор в чекпоинтах никогда не двигался с инициализации (проба).
2. **Stuck v2 на v1-весах**: код считает delta по prox-EMA с порогом из чекпоинта 0.45 (или дефолт 0.70 / shim 0.05 — три разных числа, §6); step_00602k обучен на zm-delta. Воспроизводимость v1-замеров текущим кодом не гарантирована.
3. **Route decode-conditioning мёртв**: `route_proj` = 0 во всех проверенных BC-чекпоинтах (last/last_r1), route-головы обучены только как классификаторы; в step_00602k route-модуля нет вовсе (fresh random + zero proj = инертно).
4. **trk_res и aim_res скрытно активны в step_00602k**: ключи есть (BC пишет сырой state_dict целиком) ⇒ флаги по presence-key; нормы ненулевые после PPO (0.107/0.053 при нуле на PPO-init). Из конфигурации запуска это не видно.
5. **Legacy sequential prox-маршрут** (`fuse=False`, проходы vision→prox→both в `forward:978-985`) недостижим в triloop-деплое; `_fuse_attn` — намеренный RuntimeError.
6. **DMChooser strict-load** для «сырых» pre-R1 state'ов (route_*) по коду роняет загрузку; спасает только путь через `load_model`→полный state_dict (`eval_corticalloop_live.py:91-97`). *(Не запускалось.)*
7. **`decode_all_turn_logits_step` расходится с `decode_logits`**: нет route-прибавки (`2032-2075` vs `2008-2012`).
8. **`explain()` игнорирует escape**: trace-режим DMChooser молча отключает escape (`agent.py:236-243` vs `163-171`).
9. **Контрактивные режимы петли** (ms_ccl gate/anchor, edc slot_eps, delib score/stuck heads — `716-749`, `1014-1030`, `1086-1099`) присутствуют в коде, в деплое не инстанцируются (`contractive_mode='none'` по отсутствию ключей).
10. **Тренировочные головы вне модели**: Stage3Heads (fut4/16, retro32, stuck, lc, aux_chunk, odo, egomap), WalkHeads[3], model.aux/aux_chunk — на инференс не влияют, в чекпоинте не едут (кроме walk_heads, пишущихся рядом в BC-файле).
11. **`value_head` p_pre-половина zero-init** (`1274`) — критика PPO для CorticalLoop берёт p_pre через detach (`2077-2080`); до ACP-претренинга вклад p_pre в value = 0 по построению.
12. **Устаревший docstring** в `compute_positional_stuck` («35/24», `corticalloop_s3.py:151`) при импортированных реальных константах 17/32 (`31`; `evaluate.py:9-10`) — доверять константам, не докстроке.
13. **Impalа-стек**: кадры 1–3 из стека 4 трактами CorticalLoop не читаются (только последний) — любой «stack=4» эффект идёт через env-стор (история кадров для legacy-моделей), не через веса.
14. **`encode_s1` next_state теряет triloop/stuck поля** (None) — при продолжении с такого состояния веточный путь требует prox_depth и упадёт с RuntimeError (`1463-1478`, `1561-1562`).

*Не проверено (явно): содержимое `data/dagger_r*`; критерий выбора `best.pt` внутри PPO-запуска; пересечение seed-диапазонов eval (50000+) со всеми тренировочными наборами, кроме перечисленных; фактический запуск DMChooser-strict кейса п.6.*
