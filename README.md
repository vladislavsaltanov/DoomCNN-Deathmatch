# DoomCNN: агент для ViZDoom deathmatch по пикселям

Нейросеть играет deathmatch в ViZDoom [1, 27] против 7 встроенных ботов. Она видит только экран (4 последних серых кадра 320×240) и строку состояния: здоровье, броню, патроны, оружие. Каждый шаг сеть выбирает четыре действия сразу: движение, поворот на точный угол, выстрел и смену оружия. Постановка взята из соревнований ViZDoom [2], где играли Arnold [3] и IntelAct [4]; рекуррентную сеть для частично наблюдаемой игры предлагали в DRQN [5].

Сеть обучена имитацией учителя-читера (behavior cloning [8] и DAgger [9]), а затем дообучена с подкреплением (PPO [13]). В первой серии экспериментов (E6–E7, `GRU` [7], одна карта `MAP02`) агент обогнал учителя на базовой графике (15.6 против 11.9, 131 %) и набрал 41 % учителя на незнакомой графике (лучшая модель — 52 %). Во второй серии (E9, E4, E4b v2) решался перенос на незнакомую планировку карты (`MAP05` в `cig_with_unknown.wad`): замена памяти на `RG-LRU` [25], регуляризация памяти и мультикарточный PPO на `MAP02–04` подняли результат на `MAP05` с 0.50 до **4.12** фрага, а долю застреваний снизили с 18.6 % до **0.5 %**.

Это вторая часть курсовой. Первая часть — агент для `defend_the_center` — находится в отдельном репозитории [`DoomCNN-Defend_The_Center`](https://github.com/vladislavsaltanov/DoomCNN-Defend_The_Center).

![Прогресс на новой карте MAP05](reports/dm/e9_memory/e9_fig1_progression.png)

## Новая карта (E9, E4, E4b v2)

Обучение идёт на трёх картах (`MAP02`, `MAP03`, `MAP04`); **`MAP05` не используется ни в обучении, ни в валидации** и служит проверкой переноса на незнакомую геометрию. Все замеры ниже — 40 матчей по 1050 шагов (seed `50000:50040`), парные 95-процентные bootstrap-интервалы [22] (звёздочка `*` — интервал не содержит 0). Встроенные боты на `MAP05` набирают в медиане около 7.5 фрагов, лучший бот — около 12.

| модель | метод | MAP02 | MAP03 | MAP04 | MAP05 | stuck (MAP05) |
|---|---|---:|---:|---:|---:|---:|
| `gru_w128_r3` (контроль E5) | DAgger r3, `GRU` | 3.62 | 3.00 | 0.72 | 0.50 | 18.6 % |
| `rg_lru + G4a r1` (s0) | BC + DAgger r1, `RG-LRU`, сдвиг ±4 px | 5.88 | 3.62 | 2.50 | 1.85 | 4.3 % |
| `ppo_e4_rglru` (E4) | + PPO 1 млн шагов на `MAP02–04` | 7.42 | 8.42 | 5.35 | 3.52 | 1.0 % |
| **`ppo_e4_rglru_2m_polish` (E4b v2)** | **+ PPO 1 млн шагов (доводка поведения и оружия)** | **8.47** | **11.03** | **7.92** | **4.12** | **0.5 %** |

Для ориентира на `MAP05`: старый однокарточный PPO (`ppo_e6c`, `GRU`) набирал 2.52 фрага, контрастный мультикарточный 1M PPO на `GRU` (`ppo_e4_gru`, те же параметры, что у `E4`) — 3.98 фрага (val 7.47 против 7.43 у базового `E4`). По трём сидам имитации `rg_lru + G4a r1` даёт в среднем 1.58 фрага на `MAP05` и 5.54 на `MAP02`.

Сравнение `E4b v2` с базовым `E4` на 4 картах (40 матчей, парные разности `E4b v2 − E4`):

| карта | `E4` (фраги / смерти / предметы / stuck) | `E4b v2` (фраги / смерти / предметы / stuck) | `E4b v2 − E4` (фраги) | `nomem − base` (`E4b v2`) |
|---|---|---|---|---:|
| `MAP02` | 7.42 / 3.80 / 7.17 / 0.112 | **8.47** / 3.40 / 8.47 / 0.099 (win 60.0 %) | +1.05 [−0.53, +2.63] | **−6.48*** |
| `MAP03` | 8.42 / 5.65 / 4.12 / 0.001 | **11.03** / 4.85 / 5.15 / 0.003 (win 65.0 %) | **+2.60*** [+1.45, +3.83] | **−8.35*** |
| `MAP04` | 5.35 / 5.50 / 6.00 / 0.018 | **7.92** / 5.80 / 6.85 / 0.004 (win 47.5 %) | **+2.58*** [+1.35, +3.80] | **−6.58*** |
| `MAP05` | 3.52 / 5.45 / 3.02 / 0.010 | **4.12** / 5.65 / 4.45 / 0.005 (win 0.0 %) | +0.60 [−0.43, +1.73] | **−3.00*** |

Валидация на `MAP02–04` (30 матчей) росла на каждом срезе `E4b v2`: 7.43 → 7.90 → 8.53 → 9.00 → 9.33 (`K/D = 1.74`). На `MAP05` выросли подбор предметов (+1.43*), пробег (+2034* до 25716) и доля SSG (с 19.5 % до 26.4 %).

![Аудит памяти на 4 картах](reports/dm/e9_memory/e9_fig3_memory_audit_4maps.png)

Проверка памяти на `MAP05`:
- Без памяти (`--no-memory`) `E4b v2` теряет **3.00*** фрага (базовый `E4` падал с 3.52 до 0.23, а застревания росли в 6 раз). Память реально нужна на всех четырёх картах.
- Сброс состояния каждые 32 шага (`--reset-every 32`) на `E4b v2` ничего не меняет: 4.125 против 4.125 (+0.000 [−1.000, +1.025]); сброс каждые 16 шагов даёт 3.800 (−0.325 [−1.450, +0.776]). У базового `E4` сброс каждые 16 шагов давал −0.82* [−1.60, −0.05].

![Горизонт памяти на MAP05](reports/dm/e9_memory/e9_fig4_horizon_map05.png)

Что не сработало и во что упёрлись:
- **Пулинги вместо `flatten` (G2) сломали прицел.** Замена `flatten` (30.7 млн параметров в первом линейном слое) на `coord_avgpool` (0.79 млн) и `spatial_softmax` (0.13 млн) уронила фраги на `MAP05` до 0.00–0.20 — пулинг размывает сетку 8×12 и сбивает наведение. Отучить сеть от пиксельной привязки к `MAP02` без потери прицела удалось случайным сдвигом кадра ±4 px (`--aug-shift 4`, G4a).
- **Второй и третий раунды DAgger на `RG-LRU` (G5) ухудшили игру.** `MAP05` просел с 1.85 (r1) до 0.55 (r2) и 0.42 (r3), застревания выросли до 28–33 %. Замер состояния (`g_inspect.py`, `g_probe.py`) показал, что веса затухания `lam` почти не меняются и норма `||h_t||` держится в пределах 100–130, но перед стеной статичный кадр роняет вентиль `r_t` до 0.24, из-за чего `a_t = a^(8*r_t) → 1` и состояние замерзает в цикле застревания. Остановка на `r1` и переход в мультикарточный PPO сняли проблему.
- **`minGRU` [26] и голова `ego` не дали выигрыша.** Обе ветки проиграли `RG-LRU` на r1 и были закрыты.
- **Фарм смены оружия в `E4b v1`.** Бонус за переключение оружия привёл к спаму кнопки к шагу 198k; в `E4b v2` добавили кулдаун 4 шага, лимит не больше 2 оплачиваемых переключений за жизнь и награды `strong_hit` / `strong_kill`. При этом на оценке `E4b v2` всё равно почти не жмёт `next_weapon` сам (вероятность действия в PPO заперта около нуля).
- **Потолок на `MAP05` около 4.12.** Нулевая просадка на `reset32` при пробеге 25716 и застревании 0.5 % говорит о том, что память работает в окне 1–16 шагов (дуэль, поворот за угол), но карты матча агент не строит, а планировку знакомых `MAP02–04` держат 30.7 млн весов `flatten`.

Графики `e9_fig1..5.png` построены на срезе E9/E4 до `E4b v2`; полные JSON-отчёты `E4b v2` лежат в `reports/dm/e9_memory/e4b_polish_*.json`.

## Незнакомая графика на MAP02 (E6–E7)

Финальный test этапа E7: 40 матчей на базовой графике `MAP02` и по 8 на 6 test-вариантах текстур и спрайтов; ни эти seed, ни эти варианты не использовались в обучении и выборе моделей. Отчёт: [`reports/dm/e7_test/e7_test.md`](reports/dm/e7_test/e7_test.md), галерея: [`e7_gallery.md`](reports/dm/e7_test/e7_gallery.md).

| критерий спека | значение | выполнен |
|---|---|---|
| база: ≥ 70 % фрагов учителя | **131 %** (15.57 против 11.88) | да |
| незнакомая графика: ≥ 60 % учителя | 41 % (лучшая модель E6d — 52 %) | **нет** |
| незнакомая графика: значимо больше ученика только на базовой графике | +3.81 [+2.83, +4.77] | да |
| память: M1 − M0 при равных данных, точность ответа | +0.64 [+0.03, +1.20] | да |

У итоговой модели E6c обнуление `GRU` на каждом шаге отнимало 6.3 фрага из 9.7. На смешанных вариантах (новые текстуры и новый спрайт бота вместе) ученики проседали до 0.5–2.3 фрага против 10–12 у учителя.

![test E7](reports/dm/e7_test/e7_ladder.png)

Выбор моделей E6 (60 свежих матчей по 2 минуты: 40 на базовой графике и 20 на незнакомых вариантах):

| модель | метод | фраги | доля учителя | первое место из 8 |
|---|---|---|---|---|
| учитель | скрипт-читер: A* [21], мгновенный прицел, видит только видимых ботов | 11.65 [10.58, 12.73] | 100 % | 68 % |
| **итоговая E6** (`ppo_e6c_01001k`) | + PPO 1 млн шагов со случайными точками появления и наградой за редкие районы | **13.20** [11.62, 14.75] | **113 %** | 73 % |
| `ppo_explore_01001k` (E6b) | + PPO 1 млн шагов с наградой за движение по карте | 11.77 [10.40, 13.08] | 101 % | 75 % |
| `ppo_kl_03000k` (E6) | DAgger-ученик + PPO 3 млн шагов | 10.22 [8.88, 11.53] | 88 % | 68 % |
| `dagger_sp_r2` | имитация + DAgger + пространственные головы | 4.83 [3.93, 5.68] | 41 % | 25 % |
| `dm3_m1_aux` | имитация (BC) + вспомогательные головы | 4.53 [3.73, 5.35] | 39 % | 17 % |

Отрицательные результаты этапа E6:
- **Имитация упёрлась примерно в 40 % учителя.** Причина — скрытая цель и память учителя: в похожих кадрах ученик получает разные метки и учит их среднее [11, 12].
- **Подсказки учителя в PPO (kickstarting [16]) ломают политику.** С весом 1 за 250 тыс. шагов val упал с 3.57 до 1.06, застревание выросло до 42 %. Работает якорь KL к стартовой политике.
- **Большой вес данных DAgger (×5) сломал движение:** застревание выросло до 15 %.

Полные отчёты по срезам — [`reports/dm/README.md`](reports/dm/README.md).

## Как получена итоговая модель

1. **Учитель-читер** (`doomagent.dm.teacher`) по схеме привилегированного эксперта [10]: A* [21] по `NavGrid` (перестраивается при смене карты), видит только видимых на экране ботов (от 50 px), мгновенно наводится и выбирает оружие по дистанции.
2. **Данные:** R0 (300 матчей на базовой графике `MAP02`), R1 (192 матча на 16 вариантах графики), записи учителя на `MAP03` и `MAP04`, затем один раунд DAgger (`r1`) на `MAP02–04`.
3. **Имитация (BC [8] + DAgger r1 [9]):**
   - NatureCNN [6] → `flatten` + вектор HUD (`22` признака) → `RG-LRU` [25] (`hidden = 512`, отрезки `seg_len = 128`) с residual-обходом (`--rnn-residual`) и `--memory-dropout 0.15`;
   - вспомогательные и пространственные головы (`egomap`, одометрия, цель) [17] без привязки к абсолютным координатам карты (`--no-map-pose`);
   - отражение кадра, аугментации яркости/контраста и сдвиг окна ±4 px (`--aug-shift 4`).
4. **Мультикарточный PPO** [13] (`doomagent.dm.ppo`):
   - **асимметричный критик** [15] (привилегированный вектор из 21 признака с обнулёнными `x/y` для переноса между картами);
   - равная смесь `MAP02`, `MAP03`, `MAP04` (`8` сред, `seg_len = 128`, `mb_windows = 4`, температура `0.5`, якорь KL к стартовой политике);
   - **E4 (1 млн шагов, ~2.5 ч на RTX 3060 Ti):** старт с `rg_lru + G4a r1`, формирующая награда [19] и редкие районы [18] из E6c;
   - **E4b v2 (+1 млн шагов, ~3 ч):** старт с `E4`, перенос KL-якоря, штрафы за осцилляции, резкие развороты и промедление перед выстрелом, одноразовые районы (`Regions(once=True)`), награды `strong_hit`/`strong_kill` и кулдаун на смену оружия.

Журнал всех решений, замеров и сбоев: [`research_log_dm.md`](research_log_dm.md).

## Структура (deathmatch)

| путь | что там |
| --- | --- |
| `src/doomagent/dm/` | среда, учитель, оружие (`weapons.py`), навигация, модель, ядра памяти (`rnn.py`: `GRU`, `LSTM`, `minGRU`, `RG-LRU`), обучение (`train`, `dagger`, `ppo`, `rlenv`), оценка, панель |
| `scripts/dm/` | обучение (`dm_ppo.py`, `e9_dagger.py`), оценка и парные ДИ (`dm_eval.py`, `dm_holdout.py`, `pair_ci.py`, `g_inspect.py`), графики и видео (`dm_e9_figures.py`, `dm_play.py`, `dm_demo_video.py`, `dm_ppo_timelapse.py`, `dm_reward_video.py`) |
| `tests/dm/` | тесты (426 тестов вместе с `tests/test_variants.py`; помеченные `vizdoom` требуют рабочий ViZDoom) |
| `reports/dm/` | отчёты, JSON-замеры и графики по этапам (`e6_ppo/`, `e7_test/`, `e9_memory/`) |
| `research_log_dm.md` | журнал исследования deathmatch |

Модели (`runs/`), данные (`data/`) и видео (`artifacts/**/*.mp4`) в репозиторий не входят: они большие и воспроизводятся скриптами.

## Запуск

Установка — как в первой части, Windows: [`WINDOWS.md`](WINDOWS.md).

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu132
.venv\Scripts\python -m pip install -r requirements-lock.txt
.venv\Scripts\python -m pip install -e .
.venv\Scripts\python -m pytest -q tests/dm tests/test_variants.py
```

Оценка модели на `MAP05` с проверкой памяти (`--no-memory` и `--reset-every`):

```powershell
.venv\Scripts\python scripts\dm\dm_eval.py --models runs\dm\e9\ppo_e4_rglru_2m_polish_best.pt --no-memory runs\dm\e9\ppo_e4_rglru_2m_polish_best.pt --reset-every 16 32 --pwad .venv\Lib\site-packages\vizdoom\scenarios\cig_with_unknown.wad --doom-map map05 --seeds 50000:50040 --out reports\dm\e9_memory\e4b_polish_map05.json
```

Посмотреть игру модели или записать видео с HUD и таймлапс обучения:

```powershell
.venv\Scripts\python scripts\dm\dm_play.py --who runs\dm\e6\ppo_e6c_01001k.pt --seed 36005 --boxes --hud --map
.venv\Scripts\python scripts\dm\dm_reward_video.py --model runs\dm\e9\ppo_e4_rglru_2m_polish\best.pt --pwad .venv\Lib\site-packages\vizdoom\scenarios\cig_with_unknown.wad --doom-map map05 --seed 50002 --seconds 120 --out artifacts\dm\e9_memory\e4b_reward_hud_map05_s50002.mp4
.venv\Scripts\python scripts\dm\dm_ppo_timelapse.py --log runs\dm\e9\ppo_e4_rglru_2m_polish\log.jsonl --out artifacts\dm\e9_memory\e4b_training_timelapse.mp4
```

Панель: живая игра, вид сети, кривые обучения — `.venv\Scripts\python -m doomagent.dm.dashboard`, затем http://127.0.0.1:8766.

## Первая часть: defend_the_center

Первая часть курсовой вынесена в отдельный репозиторий [`DoomCNN-Defend_The_Center`](https://github.com/vladislavsaltanov/DoomCNN-Defend_The_Center). Там находятся исходный код, отчёты и журнал исследования [`research_log.md`](https://github.com/vladislavsaltanov/DoomCNN-Defend_The_Center/blob/main/research_log.md).

Свёрточная сеть играет `defend_the_center` по 4 кадрам 160×120. Конвейер тот же: учитель → имитация → варианты графики → DAgger → PPO со штрафом за кручение. На test итоговая модель наравне с учителем и на базовой графике (22.97 против 22.89), и на незнакомой (21.15 против 20.96). Отсюда в deathmatch перешли конвейер, проверка на свежих seed с парными разностями и свёртки итоговой модели как инициализация.

## Технологии

Сеть, обучение с учителем и анализ нейронов написаны на PyTorch [30], расчёты — на NumPy [33], кадры обрабатывает OpenCV [36], рисунки и графики строят matplotlib [35] и Pillow [37]; карты нейронов проецируются t-SNE [24] из scikit-learn [34]. Оптимизатор — Adam [20]; преимущества в PPO считаются по GAE [14]. Среда — ViZDoom [27] с графикой Freedoom [28]; варианты графики собираются правкой WAD-файлов [29]. Seed игры задаёт генератор Mersenne Twister [23]. Первая часть использует Stable-Baselines3 [31] и Gymnasium [32]. Тесты — pytest [38], видео склеивает FFmpeg [39].

## Список литературы

Публикации:

1. Kempka M. и др. ViZDoom: A Doom-based AI research platform for visual reinforcement learning // 2016 IEEE Conference on Computational Intelligence and Games (CIG). 2016. P. 1–8. arXiv:1605.02097.
2. Wydmuch M., Kempka M., Jaśkowski W. ViZDoom Competitions: Playing Doom from Pixels // IEEE Transactions on Games. 2019. Vol. 11, № 3. P. 248–259. arXiv:1809.03470.
3. Lample G., Chaplot D. S. Playing FPS Games with Deep Reinforcement Learning // Proceedings of the AAAI Conference on Artificial Intelligence. 2017. Vol. 31, № 1. arXiv:1609.05521.
4. Dosovitskiy A., Koltun V. Learning to Act by Predicting the Future // International Conference on Learning Representations (ICLR). 2017. arXiv:1611.01779.
5. Hausknecht M., Stone P. Deep Recurrent Q-Learning for Partially Observable MDPs // AAAI Fall Symposium Series. 2015. arXiv:1507.06527.
6. Mnih V. и др. Human-level control through deep reinforcement learning // Nature. 2015. Vol. 518. P. 529–533.
7. Cho K. и др. Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation // Proceedings of EMNLP. 2014. P. 1724–1734. arXiv:1406.1078.
8. Pomerleau D. A. ALVINN: An Autonomous Land Vehicle in a Neural Network // Advances in Neural Information Processing Systems 1. 1989. P. 305–313.
9. Ross S., Gordon G., Bagnell D. A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning // Proceedings of AISTATS, PMLR. 2011. Vol. 15. P. 627–635. arXiv:1011.0686.
10. Chen D., Zhou B., Koltun V., Krähenbühl P. Learning by Cheating // Proceedings of the Conference on Robot Learning (CoRL), PMLR. 2019. Vol. 100. P. 66–75. arXiv:1912.12294.
11. Codevilla F. и др. End-to-end Driving via Conditional Imitation Learning // 2018 IEEE International Conference on Robotics and Automation (ICRA). 2018. P. 4693–4700. arXiv:1710.02410.
12. Weihs L. и др. Bridging the Imitation Gap by Adaptive Insubordination // Advances in Neural Information Processing Systems 34. 2021. arXiv:2007.12173.
13. Schulman J. и др. Proximal Policy Optimization Algorithms. 2017. arXiv:1707.06347.
14. Schulman J. и др. High-Dimensional Continuous Control Using Generalized Advantage Estimation // International Conference on Learning Representations (ICLR). 2016. arXiv:1506.02438.
15. Pinto L. и др. Asymmetric Actor Critic for Image-Based Robot Learning // Robotics: Science and Systems. 2018. arXiv:1710.06542.
16. Schmitt S. и др. Kickstarting Deep Reinforcement Learning. 2018. arXiv:1803.03835.
17. Jaderberg M. и др. Reinforcement Learning with Unsupervised Auxiliary Tasks // International Conference on Learning Representations (ICLR). 2017. arXiv:1611.05397.
18. Bellemare M. и др. Unifying Count-Based Exploration and Intrinsic Motivation // Advances in Neural Information Processing Systems 29. 2016. P. 1471–1479. arXiv:1606.01868.
19. Ng A. Y., Harada D., Russell S. Policy invariance under reward transformations: Theory and application to reward shaping // Proceedings of the 16th International Conference on Machine Learning (ICML). 1999. P. 278–287.
20. Kingma D. P., Ba J. Adam: A Method for Stochastic Optimization // International Conference on Learning Representations (ICLR). 2015. arXiv:1412.6980.
21. Hart P. E., Nilsson N. J., Raphael B. A Formal Basis for the Heuristic Determination of Minimum Cost Paths // IEEE Transactions on Systems Science and Cybernetics. 1968. Vol. 4, № 2. P. 100–107.
22. Efron B., Tibshirani R. J. An Introduction to the Bootstrap. New York: Chapman & Hall, 1993. 436 p.
23. Matsumoto M., Nishimura T. Mersenne Twister: a 623-dimensionally equidistributed uniform pseudorandom number generator // ACM Transactions on Modeling and Computer Simulation. 1998. Vol. 8, № 1. P. 3–30.
24. van der Maaten L., Hinton G. Visualizing Data using t-SNE // Journal of Machine Learning Research. 2008. Vol. 9. P. 2579–2605.
25. De S. и др. Griffin: Mixing Gated Linear Recurrences with Local Attention for Efficient Language Models. 2024. arXiv:2402.19427.
26. Feng L. и др. Were RNNs All We Needed? 2024. arXiv:2410.01201.

Программные средства и данные:

27. ViZDoom 1.3.2 [Электронный ресурс]. URL: https://github.com/Farama-Foundation/ViZDoom
28. Freedoom: free content game based on the Doom engine [Электронный ресурс]. URL: https://freedoom.github.io/
29. Doom Wiki. WAD [Электронный ресурс]. URL: https://doomwiki.org/wiki/WAD
30. Paszke A. и др. PyTorch: An Imperative Style, High-Performance Deep Learning Library // Advances in Neural Information Processing Systems 32. 2019. arXiv:1912.01703. Версия 2.14.1.
31. Raffin A. и др. Stable-Baselines3: Reliable Reinforcement Learning Implementations // Journal of Machine Learning Research. 2021. Vol. 22, № 268. P. 1–8. Версия 2.9.0.
32. Towers M. и др. Gymnasium: A Standard Interface for Reinforcement Learning Environments. 2024. arXiv:2407.17032. Версия 1.4.0.
33. Harris C. R. и др. Array programming with NumPy // Nature. 2020. Vol. 585. P. 357–362. Версия 2.5.4.
34. Pedregosa F. и др. Scikit-learn: Machine Learning in Python // Journal of Machine Learning Research. 2011. Vol. 12. P. 2825–2830. Версия 1.9.1.
35. Hunter J. D. Matplotlib: A 2D Graphics Environment // Computing in Science & Engineering. 2007. Vol. 9, № 3. P. 90–95. Версия 3.11.2.
36. Bradski G. The OpenCV Library // Dr. Dobb's Journal of Software Tools. 2000. Версия opencv-python 5.0.0.93.
37. Pillow (PIL Fork) 13.0.0 [Электронный ресурс]. URL: https://python-pillow.org/
38. pytest 9.1.1 [Электронный ресурс]. URL: https://docs.pytest.org/
39. FFmpeg [Электронный ресурс]. URL: https://ffmpeg.org/

## Благодарности

[ViZDoom](https://github.com/Farama-Foundation/ViZDoom), [Freedoom](https://freedoom.github.io/),
[Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3), PyTorch.
[Claude Code](https://claude.com/claude-code) (Anthropic, Opus 5.5), [Google Antigravity](https://antigravity.google/) (Google, Gemini 4 Neon)
