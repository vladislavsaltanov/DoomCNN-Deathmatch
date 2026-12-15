# Task State (compact — cleaned 2026-12-14; full history in research_log_dm.md + reports/dm/HANDOFF_TRILOOP_2026-12-14.md)

## Обязательные правила ведения (сохранено по указанию владельца)
- **Всегда обновлять `research_log_dm.md` И `TASK_STATE.md`** на каждой вехе (стадия, гейт, вердикт, запуск обучения) — в одном коммите с результатом. Пропуск лога = дефект процесса (уроки 2026-12-12/13).
- Слова пользователя несут максимальный вес: каждый пункт — принят / в очередь с причиной и ценой / отклонён с показанной причиной. Молча игнорировать или выборочно брать удобное запрещено.
- Post-implementation verification: после каждой реализации — сверка с письменным планом пункт за пунктом с доказательствами (grep/тесты/логи), все отклонения перечислены явно до доклада о готовности.
- Отчётность раздельно: (1) текущий прогон — только его результаты, при отсутствии прямо «результатов ещё нет»; (2) прошлое — по одной строке с пометкой; (3) оценки — помечены как оценки. Сначала короткий прямой ответ на заданный вопрос.
- Ресурсы: использовать все ресурсы машины максимум; параллельные GPU-процессы разрешены при отсутствии гонок и сохранности данных (отдельные выходы/директории, контроль VRAM). Правило «один GPU-процесс» из старых хендоффов снято владельцем.
- 401k полностью отброшен: не деливерабл, не фолбэк, не инициализация, не референс, не записывающий студент. Измерения 401k — только исторический факт лога.

## Текущий деливерабл
- `runs/dm/triloop_ppo/step_00602k.pt` + clean-code режим: `gates_off=True` (дефолт), escape ON + **STAY-latch k=12** (`--mode stay_latch` в eval_corticalloop_live.py). Квалификация: E0-clean v2 pooled 3.958f / 1cat за 192 (сиды 80000+); свежие 54000+ MAP01/23/31 — 0 cat. Исторический E0-конфиг (v1@0.45, pass_coefs on) superseded.
- E0 (escape ON, свежие сиды 53000+ ×48/карта): MAP01 4.479f/1cat (53029); MAP17 1.854f/0cat; MAP23 3.604f/7cat; MAP27 4.667f/0cat; MAP31 2.667f/3cat. OOD pooled 3.198 (бар ≥3.0 PASS), OOD cats 10/192 (бар ≤14 PASS), MAP01 ≥3.8 PASS, MAP01 bad30=0 нарушен одним сидом — рулинг владельца не принят.
- Оговорка гейта: MAP17/23/27/31 частично видены в BC (round0); единственная полностью чистая карта — MAP01. Честный OOD требует нового WAD (пак из 30 карт исчерпан).

## Статус стадий TRILOOP
- H1 proximity PASS (14.4u/49.2u, same-wall repeatability 30.7u ≤32 по тексту плана).
- H2 vision PASS-CONDITIONAL (agreement parity; grouped stuck-AUC неразрешён при n_pos≈33).
- Сборка A (branch-independent + H3 + третий проход): smoke1 FAIL MAP17 → абляции (vision-readout отравляет OOD, gates вредны, proximity несёт) → dropout-ретрен smoke2 (MAP01 PASS, MAP17 4cat) → DAgger+counter smoke3 FAIL (те же 4 сида) → E2 escape: oracle cats 4→0, onboard воспроизвёл (MAP17 0/24, MAP01 0/24 при 2.875f).
- Стадия P (PPO 1M, якорь prior 0.03→0.02, collect obsidian train, escape eval-only): отбор step_00602k (MAP01 4.083/0cat, MAP17 2.167/0cat на screen-сидах) → E0 выше.
- R1 (route-лосс): мёртв в обоих исполнениях (U1 0.150 vs Евклид 0.281; топология не вложилась); первый прогон дополнительно инвалиден багом загрузчика меток (исправлен).
- Счётчики: v1 (деплой) — MAP23-кластер из 7 cats обусловлен слепотой к stand+spin и врагам в кадре; v2 (prox-windowed eps0.70) мёртв (MAP23 7→11); v3 (порог 16) — MAP01 чист, MAP23 хуже (9). Ни один не принят кроме v1 в деливерабле.
- ROLLOOP (clean-slate consult): стоп-гейт F1 PASS (0.903), F2 PASS (AUC 0.963), F3 FAIL (RGS→геодезия 0.110 < Евклид 0.238), F4 FAIL (precision 0.704 < 0.8) — не строится по последовательности minimax.

## Корневые установленные факты
- Восстановление из застревания отсутствует в BC-данных по построению (учитель не застревает 0.1%) — корень абсорбирующих аттракторов.
- Катастрофы — аттракторы политики, не карты (случайная политика убегает со всех сидов; учитель MAP17 4.92f/0cat).
- Ветви согласны в застревании (disagreement-триггер мёртв); движение врагов раздувает z0-дельту (счётчик v1 слеп на MAP23).
- Скрытые механизмы в деплое: aim_res/trk_* активны по presence-key (нарушение инварианта §2.7, эффекта на argmax ~0); pass_coefs мёртв в обучении при gates_off=True.

## GEO-LOOP ruling 2026-12-14 (owner: Gemini synthesis = golden truth)
- Диспозиции §5.2 приняты целиком (см. research_log_dm.md 2026-12-14): E0 = замороженный бейзлайн, MAP01-бар → ≤1/48 на E0-clean; чистый WAD первым; ROLLOOP → GEO-LOOP только через F4-RF2O/F2-SE2/F3-Split; WedgeExec только до PPO; V7 приоритет №2; мёртвые механизмы удалять; ARDwRNI отложен; v3-E0 отклонён; PROX/GHOST/LEAP-VO закрыты; порог stuck≥30% везде.
- Фаза 0 код: stk_mode явный, gates_off=True по умолчанию в DMAgent/DMChooser, escape-сброс на респавне + explain-паритет + K5-счётчики, DMChooser route-толерантность, шим eps 0.70, флаги route_off/zero_aim_res/zero_trk_res. Тесты stageA 12 passed.
- Парный контроль MAP01×48 готов (clean-code 602k): baseline 4.083f/0cat, no_aim_trk 4.000f/0cat (паритет +0.083f парно), K5 latch=0 в обоих. MAP23-пара пропущена (Step A). Дамп — no_aim_trk.
- Smoke дампа PASS (4/4). Step B готов: 28/30 карт v2 прошли teacher-фильтр (stuck<0.05); первичные 8 OOD = MAP03/04/06/13/14/17/20/24 (5 статических + 3 lifts=0), reserve vault = 20 карт; манифест configs/dm/obsidian_dm_v2.json.
- Дамп Step C готов (142/142). **Фаза 1 таблица: F4 FAIL, F2 FAIL, F3b FAIL, F3a mixed** (detour +24.9pp PASS, overall −1.8pp FAIL). Консультация Minimax-m4-max: щит = STAY-latch по потоку действий (не геометрия), P_geo/B закрыты измерениями, scan-diff только узкой рукой; очередь №1 калибровка воронки+оружие → №2 STAY-latch с чистым бейзлайном → №3 aim-oracle → №4 разморозка S1 условно. Phase 2 (GEO-LOOP) не строится. Старт №1/№2 — по решению владельца.
- Перезаписанные JSON (TRILOOP_H1_report_run3, diag_understanding_probes, TRILOOP_stageA_offline): помечены этим пунктом как исторические, не переименовываются (ссылки в логах).

## Открытые вопросы / следующее
1. План масштабирования V7 принят: `reports/dm/V7_scaling_plan_2026-12-14.md` (BC 3–5M сценарно-разнообразный с разморозкой голов → DAgger 3–5M итеративно → PPO 1–5M с progressive unfreezing heads→aim/swa→top backbone, послойный KL-якорь; proximity заморожен). Цена ~3–5 суток.
2. PPO-транш 301k отклонён → откат к 602k clean+STAY. Новые паки валидированы (+87 карт; всего 110 train-карт в `configs/dm/train_packs.json`, гейты v2 заперты). Shadow-Teacher Split: доминирует **Arm A Nav-Oracle** (MAP01 10.125f vs 4.625, MAP23 8.750f vs 4.667, 0 cat) → узкое место V7 = навигация/поиск/оружие вне боя; Arm B +2.1/+0.4 (3cat на MAP23), Arm C ~0. Дальше: запись BC-демо по 110 картам + сценарии, новый bc_heads лосс с разморозкой голов, DAgger, затем PPO heads-only с KL-якорем по оси «навигация/оружие».
3. Отброшено измерением: BC fine-tune от 602k (forgetting −1.5…−2.9f), оружие-правило в комбинации, геометрия P_geo/RF2O.

## V7 pivot 2026-12-15 (направления 1+2; FOV120/RGB исключён владельцем)
- **BC 1b ep0 — FAIL на всех 3 картах 57000+**: MAP01 2.750/0cat h/s 0.215 (baseline 56000+ 4.708/0cat h/s 0.63), MAP23 2.917/0cat h/s 0.461 (4.292/0cat, 0.694), MAP31 **2.042/0cat h/s 0.246** (3.417/0cat, 0.424); падение −1.37…−1.96 фрага, ep1 остановлен (bc_nav ~2.3 без тренда). Причина: размороженные головы+S2 без якоря к 602k ломают замкнутый контур (как head-only graft). Ветка BC 1b закрыта; деливерабл 602k clean+STAY не тронут.
- **Направление 1 (exploration-PPO) в коде** (`3b41afd`, `ec8d02d`): `--unfreeze-s1 heads|heads_aim|heads_aim_swa|backbone`, `--unfreeze-s2` (S2+map_mem+w_map), `ClusterNovelty` (`--cluster-bonus/--cluster-k`, 8×8 frame clusters + pseudo-count), `dm_ppo --maps-file configs/dm/train_packs.json` (110 train-карт, 4 WAD), `--collector-seed` (100000+); `_cat_cl_states` None-safe.
- **Направление 2 (явная память+планировщик) в коде** (`08dba02`): `SpatialMapMemory` (16×16 эго-карта, 16 prox-лучей, action-сдвиг/поворот через grid_sample, conv-GRU, VIN 4 итерации, readout 128 + goal head; 136k параметров); интеграция в `CorticalLoop` (`spatial_map_on`, map_state в CorticalLoopState, `p_pre += w_map(map_feat)` zero-init, fire/weapon не тронуты); `train_spatial_adapter.py` — только `map_mem`+`w_map` (153k) поверх замороженного 602k (w_map=0 → политика = 602k), aux egomap16 BCE/goal SmoothL1, move/turn CE (search×2).
- **Офлайн-прототип памяти** (660 эп. scaling, 2 эпохи, held 40 эп.): AUC 16×16 all **0.8599**, in-FOV 0.8896, **behind-FOV 0.8522**, out-of-FOV 0.8518, pooled8x8 0.8594 (WalkHeads 602k ≈0.84); goal cos 0.671; чекпоинт `runs/dm/spatial_memory/last.pt`.
- **Spatial adapter: offline PASS → живой гейт 57100+ MAP01 FAIL/ОТКАТ**: offline held nav CE 3.4206→2.5910 (turn 2.3677→1.6309, move 1.0529→0.9601), но live **2.208f/0cat**, hits/shot 0.633, stuck 3.27% (9 latch/48) vs baseline 602k на тех же сидах **4.167f/0cat**, hits/shot 0.579, stuck 0.49% (−1.96f). Стрельба не просела, но выросли застревания/неверные повороты в поиске на OOD-картах; offline nav-CE на held-эпизодах train-карт не переносится на OOD. Адаптер откатан (только история).
- **PPO map_init smoke PASS**: `triloop_602k_map_init.pt` (602k + обученная память + нулевой w_map; политика = 602k) + `--unfreeze-s1 heads --unfreeze-s2` + cluster-bonus + 110 train-карт + `--collector-seed` + prior_steps — collect/update/prior работают с map_state. Запущен exploration-PPO транш 1: 300k шагов, lr 3e-5, ent 0.002, temp 0.5, n_envs16, horizon256, ANCHOR KL β0=0.05→0.01 за 150k, shaping explore=0.05/region=0.05 (region_once)/item=0.03/weapon=0.10 + cluster 0.01, `--no-eval`, чекпоинты ~102k/205k/303k (`--ckpt-every 100000`); гейты 59000+/59100+/59200+ (MAP01/23/31×24 против 602k), E0-clean 80000+; kill: новые cat, MAP01<base−0.3f, hits/shot −15–20%, NaN/коллапс энтропии, K5 latch-взрыв.
- **PPO 102k гейт 59000+ (3 карты ×24, парно baseline 602k) — PASS с red flag**: MAP01 5.125/0cat vs 4.542/0cat (+0.583f), MAP23 4.542/0cat vs 3.958/0cat (+0.583f), MAP31 3.417/0cat vs 2.875/**1cat [59013]** (+0.542f); pooled **4.361 vs 3.792 = +0.569f**, 0 новых cat, ни одна карта не ниже baseline, на MAP23/31 stuck ниже/сопоставим. Red flag: hits/shot −22.8% MAP01 и −25.7% MAP23 (kill-порог −20%) при росте фрагов/kd; на MAP31 hits/shot −2.3% и устранена катастрофа. Решение зафиксировано явно: продолжить PPO 102400→303104 (state.pt на 102400), обязательные гейты 59100+ (204k) и 59200+ (303k), E0-clean 80000+ на финальном; при дальнейшем падении hits/shot/фрагов — откат к 102k/602k.

## Указатели
- Полная история и числа: `research_log_dm.md` (дневник по датам) и `reports/dm/HANDOFF_TRILOOP_2026-12-14.md` (5 частей + приложение литературы).
- Планы: `reports/dm/TRILOOP_plan_2026-12-12.md`, `reports/dm/stageA_triloop_plan_2026-12-12.md`, `reports/dm/h1_repeatability_design_2026-12-12.md`, `reports/dm/h2_vision_plan_2026-12-12.md`.
- Литература — стартовые точки, не ограничения: синтез своих механизмов приветствуется (правило владельца 2026-12-14).
