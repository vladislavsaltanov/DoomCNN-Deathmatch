# arXiv-дайджест 2026-12-14: разморозка, RL-файнтюнинг после BC, FPS/ViZDoom/навигация

Цель: свежие (2025–2026) работы, применимые к нашему V7-плану (BC 3–5M → DAgger → PPO с progressive unfreezing, ось «навигация/поиск/оружие вне боя»).

## 1. Что и как размораживать (PEFT / layer-selection / soft anchors)

- **MAPS — Module-Wise Proximity Scheduling** (arXiv:2511.19878). Заморозка vision-энкодера улучшает OOD (+7–25%); заморозка поздних слоёв/голов вредит. Лучший режим — **послойный proximity-якорь** с линейным ослаблением от ранних слоёв к поздним/головам (λ_max сверху вниз до 0 на головах). Вывод для нас: не изолировать слои, а якорить `backbone`/`proximity` сильнее, головы — свободнее.
- **Where to Adapt Matters** (arXiv:2610.11620) и **Layer Card** (arXiv:2602.04019): адаптация неоднородна по слоям; выбор подмножества слоёв (по resnorm/градиенту/связности) достигает уровня full-layer при заметно меньшей цене.
- **Adaptive-LoRA** (arXiv:2610.34756): 30% слоёв (8 из 28) по калибровке frozen-base zero-ablation превосходят all-layer LoRA при 3.5× меньшем числе параметров.
- **Inflection-layer LoRA** (arXiv:2511.00797): «output saturation → gradient suppression»; точечные LoRA-адаптеры в слоях с минимальной энтропией/просевшим градиентом возвращают обучающий сигнал; full unfreezing часто хуже.
- **Learning Rate Matters: Vanilla LoRA May Suffice** (arXiv:2602.04998): после подбора lr все LoRA-варианты (DoRA/PiSSA/Init[AB]...) в пределах 1–2%; главное — корректный lr, а не экзотика.
- **LoRA vs full FT forgetting** (arXiv:2603.27707): последовательный FT даёт 19.9% forgetting, LoRA (r=8, q/v) — 0.6%; «gradual unfreezing erodes stability» — чем больше разморожено, тем меньше стабильность.
- **Simple Recipe Works (CRL-VLA)** (arXiv:2603.11653): в continual RL для VLA **LoRA + on-policy RL + большая pretrained-модель** дают почти нулевое забывание (<2%), лучше сложных CRL-методов. Абляции (libero-spatial): SFT вместо RL — AVG 29.9 vs 81.2 (обвал), меньшая политика 12M — 13.1, без LoRA — 7.3. Механизм: policy gradient перевзвешивает только массу в поддержке π₀ (implicit KL-minimal), SFT загоняет массу в low-prob регионы → forgetting.
- **RL's Razor** (arXiv:2509.04259): forgetting ∝ forward KL(π_θ‖π₀); on-policy RL смещён к KL-минимальным решениям, SFT — нет.

## 2. Offline→Online RL: стабильность vs пластичность

- **ANCHOR** (KL-Anchored Adaptation for Stable O2O RL, 2025): без offline replay ранний online-этап склонен к катастрофическому обвалу; помогает **KL-якорь к offline-policy с линейной аннеализацией β_t=β₀·max(1−t/T_KL,0)** + малый консервативный критик. Прямой рецепт для нашего PPO: сильный KL-якорь к BC/602k вначале, затем ослабление — а не постоянный слабый `prior_w 0.02→0.01`.
- **REFIT** (arXiv:2609.33127): длительная офлайн-оптимизация на статическом датасете снижает **пластичность** (метрика FAU — доля активных юнитов) даже после насыщения офлайн-перформанса; online-прирост падает. Решение: дистилляция offline-политики в **свежего студента с временно замороженной случайной долей юнитов** (ρ≈0.5), затем разморозка и online-RL. Вывод: не переобучать BC «до упора»; оставлять свежую/LoRA-ёмкость для PPO.
- **The Three Regimes of O2O RL** (arXiv:2510.01460): при сильном офлайн-prior (у нас BC+602k) сохранять stability к лучшему из (policy, dataset) и держать plasticity; выбор регуляризации зависит от того, что сильнее — политика или датасет.
- **MIFO** (EMNLP 2026): при чередовании RL→SFT **замораживать параметры, наиболее изменённые RL** (градиентная маска по важности), иначе SFT стирает RL-навыки. Наш урок WedgeExec-BC-after-PPO подтверждается; если будут supervised-раунды после RL — маскировать RL-важные веса.
- **RL finetunes sparse subnetwork** (arXiv:2507.17107, 2505.11711): RL меняет разреженное подмножество весов; заморозка «инертных» весов почти не ухудшает результат, но снижает нестабильность.
- **SSDE** (arXiv:2503.05246): continual RL через структурную разреженность (frozen forward-transfer + task-specific trainable) + реактивация «дремлющих» нейронов.
- **Offline supervision for VLA RL** (arXiv:2607.19399): гибрид — PPO + RefKL к SFT-модели (или BC-лосс на офлайн-батче) сохраняет OOD-качество RL при ~половине бюджета; RefKL (KL к frozen SFT) — наш `prior_w`.

## 3. FPS / ViZDoom / Doom (2024–2026)

- **Semantic segmentation в ViZDoom DM** (arXiv:2511.11703): RGB+SS (семантика) сильно улучшает deathmatch; SS-only экономит память, но хуже в бою; temporal stacking (SS(4)) помогает навигации на сложных картах. Идея для нас: aux-голова на видимость/тип объектов (у нас уже есть aux targets: enemy/enemy_x/items — можно усилить и добавить в BC-лосс).
- **Gunner** (PeerJ CS 2025, ViZDoom DM): ResNet+LSTM+dueling+noisy; важные инженерные детали — **action binding** (убрать стрельбу во время стрейфа), reward shaping, frame-skip 3; бьёт DQN/DRQN/Rainbow/Transformer.
- **Do We Need Transformers to Play FPS?** (arXiv:2504.17891): в ViZDoom Team Deathmatch рекуррентные DQN-DRQN стабильно лучше transformer (DTQN) — явная рекуррентность важнее модного self-attention для памяти в FPS.
- **SauerkrautLM-Doom-MultiVec** (arXiv:2604.07385): 1.3M-параметровая модель на human-демо (31k эпизодов) бьёт LLM в defend_the_center; маленькая task-specific модель + правильные данные работают.
- **Cortex** (arXiv:2607.22739): компактный BC в Quake — 10.98M transformer поверх **замороженного DINOv3 ViT**; замороженные визуальные фичи — рабочая база для BC во FPS.
- **ViZDoom Competitions** (arXiv:1809.03470, классика): боты хороши в aim/shoot, но слабы в стратегии — defense, escaping, **navigation, exploration**. Наш Shadow-Split результат (Arm A Nav-Oracle доминирует) — та же закономерность.

## 4. Навигация / исследование / иерархия (что добавить к оси V7)

- **PIG-Nav** (arXiv:2507.17220): aux-задачи для навигации — relative pose к цели, distance-to-goal, **global path (10 waypoints)**, chunked waypoint prediction; +22.6% zero-shot / +37.5% fine-tune. У нас в teacher-записях уже есть `goal`, `egomap`, `mode` — можно добавить вспомогательные навигационные лоссы в BC (goal-dir/path, distance).
- **AceAction-5M** (arXiv:2611.04241): иерархические подцели в 3D-играх (navigation/combat/interaction/recovery), аннотированные VLM-пайплайном; идея разметки фаз «вне боя» и «в бою» для весов лосса (у нас уже есть `modes` учителя!).
- **ActiveVLN** (2026): RL с GRPO для активного исследования; DAgger-пост-тренинг дорогой, RL с early-stopping — эффективнее.
- **SID** (arXiv:2509.24910): self-improving demonstrations — агент сам генерирует успешные траектории исследования, затем переобучается с нуля (отбрасывая старые); идея для наших DAgger-раундов: добавлять только успешные/релевантные роллауты, а не всё подряд.
- **Waypoints + action masking** (arXiv:2503.20078): waypoint-граф + маскирование недоступных действий ускоряет обучение; в нашем случае — escape/STAY-latch уже похожий «маскирующий» механизм.

## 5. Практические выводы для нашего плана

1. **LoRA как запасной/основной инструмент разморозки**: для 8 ГБ и защиты от забывания — LoRA-адаптеры на `swa`/`aim_strip` (+ top backbone), база заморожена; vanilla LoRA с подобранным lr достаточна (2602.04998); забывание с LoRA на порядок меньше (2603.27707; 2603.11653).
2. **ANCHOR-стиль KL-якоря в PPO**: сильный β₀ (KL к 602k/BC) в первые N шагов, затем линейная аннеализация; не постоянный слабый `prior_w`.
3. **REFIT/пластичность**: не пережаривать BC; в BC-обучении следить за насыщением (может, 1–2 эпохи), а пластичность для PPO обеспечивать свежими/LoRA-параметрами; при obsolescence BC — дистилляция с частично замороженными юнитами.
4. **MIFO-маска** на случай supervised-консолидации после RL: замораживать/маскировать веса, наиболее изменённые RL.
5. **Aux-навигационные лоссы в BC** (goal distance/relative pose, mode/phase classifier по `teacher.mode`) — дёшево, данные уже есть; может помочь оси «навигация/поиск» сильнее, чем просто CE голов.
6. **Action binding / frame-skip / aux targets** — наши головы уже раздельные (move/turn/fire/weapon), aux targets есть; можно добавить «видимость врага/предмета» сильнее в лосс.
7. **Не гнаться за transformer-глубиной**: в FPS рекуррентность важнее (2504.17891); наша память/петля — нормальный класс; важнее данные/разморозка/якоря.

## 6. Ссылки
- MAPS: https://arxiv.org/abs/2511.19878
- Layer-selective FT: https://arxiv.org/abs/2610.11620 ; Layer Card: https://arxiv.org/abs/2602.04019
- Adaptive-LoRA: https://arxiv.org/abs/2610.34756 ; Inflection LoRA: https://arxiv.org/abs/2511.00797
- LoRA lr: https://arxiv.org/abs/2602.04998 ; LoRA forgetting: https://arxiv.org/abs/2603.27707
- CRL-VLA Simple Recipe: https://arxiv.org/abs/2603.11653
- RL's Razor: https://arxiv.org/abs/2509.04259
- ANCHOR: https://geonwoo.me/assets/paper/ANCHOR.pdf
- REFIT: https://arxiv.org/abs/2609.33127
- Three Regimes O2O: https://arxiv.org/abs/2510.01460
- MIFO: https://doi.org/10.18653/2026.emnlp-main.730
- RL sparse subnetwork: https://arxiv.org/abs/2507.17107 ; https://arxiv.org/abs/2505.11711
- SSDE: https://arxiv.org/abs/2503.05246
- Offline supervision VLA-RL: https://arxiv.org/abs/2607.19399
- ViZDoom SS: https://arxiv.org/abs/2511.11703
- Gunner: https://peerj.com/articles/cs-3410/
- FPS transformers: https://arxiv.org/abs/2504.17891
- SauerkrautLM-Doom: https://arxiv.org/abs/2604.07385
- Cortex Quake: https://arxiv.org/abs/2607.22739
- ViZDoom competitions: https://arxiv.org/abs/1809.03470
- PIG-Nav: https://arxiv.org/abs/2507.17220
- AceAction: https://arxiv.org/abs/2611.04241
- SID: https://arxiv.org/abs/2509.24910
- Waypoints: https://arxiv.org/abs/2503.20078
