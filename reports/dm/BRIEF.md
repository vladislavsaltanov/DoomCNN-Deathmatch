🧭 КРАТКО О ПРОЕКТЕ · 15.12.2026, 10:11

📈 ЧТО ИДЁТ СЕЙЧАС
• Живой гейт spatial adapter на свежих 57100+ MAP01×24 (stay_latch+escape) — живых результатов пока нет; параллельно считается парный baseline 602k на тех же сидах.
• BC 1b ep0 полный гейт завершён — FAIL на всех трёх картах; ветка BC 1b закрыта, ep1 остановлен.

🧪 ЧТО СДЕЛАНО ПО НАПРАВЛЕНИЯМ 1+2
• Пространственная память SpatialMapMemory (16×16 эго-карта, action-сдвиг/поворот, conv-GRU, VIN-планировщик, 136k параметров): офлайн 2 эпохи на 660 эп. — held AUC 16×16 all 0.860, behind-FOV 0.852, pooled 8×8 0.859 (WalkHeads 602k ≈0.84); goal cos 0.671.
• Spatial adapter поверх замороженного 602k (обучаются только map_mem+w_map, 153k параметров; на старте политика бит-в-бит = 602k): held 13 эп. — teacher nav CE 3.421→2.591 (turn 2.368→1.631, move 1.053→0.960), egomap BCE 0.471. Offline-сигнал сильный, но это ещё не живая игра.
• Направление 1 в коде: PPO --unfreeze-s1 heads/heads_aim/..., --unfreeze-s2, cluster-novelty бонус (--cluster-bonus, Just Cluster It / ViZDoom), коллектор на 110 train-картах, --collector-seed 100000, --prior-steps (ANCHOR KL). PPO-транш ещё не запущен.

🟢 ЧТО ХОРОШО
• Деливерабл 602k clean+STAY не тронут: E0-clean 3.958f, 1/192 cat; baseline 56000+: MAP01 4.708/0cat, MAP23 4.292/0cat, MAP31 3.417/0cat.
• Нулевая инициализация адаптера проверена: p_pre(602k) = p_pre(новый с random map_mem + w_map=0) бит-в-бит 0.0; CUDA Graph T=1 с map_mem захватывается.
• Пространственная память уже даёт сигнал за пределами 90° FOV (behind-FOV AUC 0.852 на held).

🔴 ЧТО ПЛОХО / РИСКИ
• BC 1b ep0 провалил гейт по всем трём картам: MAP01 2.750/0cat (hits/shot 0.215) vs baseline 56000+ 4.708/0cat (0.63); MAP23 2.917/0cat (0.461) vs 4.292/0cat (0.694); MAP31 2.042/0cat (0.246) vs 3.417/0cat (0.424). ep1 остановлен (bc_nav ~2.3 без тренда, экономия ~3 ч GPU).
• Урок: offline teacher-agreement ≠ живая игра; менять головы/S2 без якоря к 602k нельзя. Offline-улучшение адаптера на held-эпизодах тех же карт может частично не переноситься на OOD-карты гейта — решает только живой парный гейт 57100+.
• Goal head памяти слабый (cos 0.671) — скрытая цель учителя из одной карты стен выводится плохо.

🎯 ПЕРСПЕКТИВЫ И ПЛАН
• Если adapter MAP01 57100+ даст ≥602k+0.3f, 0 новых cat и без просадки карты — прогнать MAP23/31, затем E0-clean 80000+.
• Затем exploration-PPO транш 1 (300k, heads+S2+map_mem, ANCHOR KL к 602k: β0=0.05→0.01 за 150k, shaping explore/region/item/weapon + cluster-bonus, 110 train-карт, seeds 100000+, --no-eval) → гейт 59000+.
• Fallback-деливерабл 602k clean+STAY остаётся нетронутым.
