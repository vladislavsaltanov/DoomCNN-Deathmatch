🧭 КРАТКО О ПРОЕКТЕ · 15.12.2026, 10:26

📈 ЧТО ИДЁТ СЕЙЧАС
• Запускается exploration-PPO транш 1 (направление 1+2): 300k шагов от безопасного `runs/dm/triloop_602k_map_init.pt` (602k + обученная память + нулевой w_map; политика на старте бит-в-бит = 602k).
• Параметры: `--unfreeze-s1 heads --unfreeze-s2`, lr 3e-5, ent 0.002, temp 0.5, n_envs 16, horizon 256, ANCHOR KL к 602k β0=0.05→0.01 за 150k, shaping explore=0.05 / region=0.05 (region_once) / item=0.03 / weapon=0.10 + cluster-novelty 0.01, 110 train-карт (4 WAD), seeds 100000+, `--no-eval`; чекпоинты ~102k/205k/303k.

🧪 ЧТО ПОКАЗАЛИ ПРОВЕРКИ
• Spatial adapter поверх 602k: offline held nav CE 3.421→2.591 (turn 2.368→1.631, move 1.053→0.960), НО живой гейт 57100+ MAP01 — **FAIL**: 2.208f/0cat, hits/shot 0.633, stuck 3.27% (9 latch/48) против baseline 602k на тех же сидах **4.167f/0cat**, hits/shot 0.579, stuck 0.49%. Стрельба не просела, но выросли застревания/неверные повороты в поиске на OOD-картах. Адаптер откатан (только история).
• PPO smoke с map_init PASS: map_state переживает collect/update/prior, trainable 1.255M/3.394M, prior_kl 0.0035.

🟢 ЧТО ХОРОШО
• Деливерабл 602k clean+STAY не тронут: E0-clean 3.958f, 1/192 cat; baseline 56000+: MAP01 4.708/0cat, MAP23 4.292/0cat, MAP31 3.417/0cat; baseline 57100+ MAP01 4.167f/0cat.
• Пространственная память офлайн работает: AUC all 0.860, behind-FOV 0.852, pooled 8×8 0.859 (WalkHeads ≈0.84).
• Направление 1 готово и проверено: partial unfreeze (heads/S2/map), cluster-novelty, multi-WAD коллектор 110 карт, collector seeds, ANCHOR prior-steps, сохранение step-чекпоинтов без eval.

🔴 ЧТО ПЛОХО / РИСКИ
• BC 1b ep0 провалил все 3 карты 57000+: MAP01 2.750, MAP23 2.917, MAP31 2.042 (0 cat, hits/shot в 1.7–2.9× ниже baseline); ep1 остановлен, ветка закрыта.
• Повторяющийся урок: offline teacher-agreement/nav-CE ≠ живая игра; любые изменения S2/голов без якоря к 602k ломают замкнутый контур. Поэтому PPO идёт с ANCHOR KL и стартует ровно с политики 602k.
• Риск PPO: shaping может фармиться кружением/избеганием боя; kill-критерии — новые cat, MAP01 < base−0.3f, hits/shot −15–20%, NaN/коллапс энтропии, K5 latch-взрыв.

🎯 ПЕРСПЕКТИВЫ И ПЛАН
• После PPO-транша 1: гейты 59000+ (шаг ~102k) / 59100+ (~205k) / 59200+ (финал) на MAP01/23/31×24 против 602k; при PASS — E0-clean 80000+ и reserve vault.
• Fallback-деливерабл 602k clean+STAY остаётся нетронутым.
