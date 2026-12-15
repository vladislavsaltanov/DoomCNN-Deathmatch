🧭 КРАТКО О ПРОЕКТЕ · 15.12.2026, 19:20

✅ ДЕЛИВЕРАБЛ: 204k + `stay_latch_osc`
• Чекпоинт: `runs/dm/triloop_ppo/step_00204k.pt` (sha256 BF8AA6DE…D6D2CA, spatial_map_on=True, 3.39M параметров; копия runs/dm/ppo_v7_t1/step_00204k.pt).
• Штатный режим деплоя: clean-code (`gates_off=True`), escape ON, STAY-latch k=12 + **osc_latch_k=24** (`--mode stay_latch_osc`). Старый `--mode stay_latch` — fallback-режим; `runs/dm/triloop_ppo/step_00602k.pt` — rollback-чекпоинт.
• Зачем osc_latch: cat 80010 на v2map06 была аттрактором «strafe_left/right + turn=0 + непрерывный fire»; STAY/stk-триггеры не ловились, fire-вето блокировало latch. Новый триггер ловит 24 шага подряд только lateral-strafe с turn=0 и обоими направлениями; на 80010 204k: было 2f/stuck 52.4%/0 latch → стало 6f/stuck 2.96%/1 latch (8 шагов).

📊 ИТОГОВЫЕ ЖИВЫЕ ГЕЙТЫ (204k + stay_latch_osc)
• Свежий парный гейт 59000+ (MAP01/23/31×24, stay_latch+escape): MAP01 4.625/0cat, MAP23 5.333/0cat, MAP31 3.833/0cat; pooled **4.597 vs baseline 602k 3.792 = +0.806f**, 0 новых cat (у 602k 1cat 59013 на MAP31 устранена). Старый режим stay_latch на тех же сидах: pooled 4.597 (идентично), т.е. osc_latch регрессии не дал.
• E0-clean 80000+ (v2 primary 8×24=192): pooled **4.333f, 0 cat / 0 bad30** vs baseline 602k 3.958f / 1cat [80006] → **+0.375f** (CI95 пер-матч [−0.005,+0.755]), pooled stuck 1.38% vs 2.36%. По картам (osc vs 602k): map03 4.500 vs 3.292 (+1.208), map04 3.750 vs 3.583 (+0.167), map06 5.333 vs 4.708 (+0.625), map13 5.208 vs 4.125 (+1.083), map14 4.542 vs 3.958 (+0.583), map17 3.625 vs 4.375 (−0.750), map20 2.167 vs 2.208 (−0.042), map24 5.542 vs 5.417 (+0.125).
• MAP17 на независимых свежих 59300+×24: 204k old stay_latch 4.833 vs base 3.833 = **+1.000f**, 0 cat у обоих → минус на E0-clean блоке 80000+ был шумом 24 сидов, не регрессией.
• Красные флаги: hits/shot на MAP01 59000 0.486 vs 0.600 (−19%, в пределах kill-порога −20% с osc); E0-clean CI95 едва пересекает 0.

❌ ОТКАЧЕНО РАНЕЕ
• PPO 303k — FAIL на 59200+ MAP01 (3.792 vs 4.792, −1.0f; prior_kl 0.093); 102k — хуже 204k (pooled 4.361 на 59000+); spatial adapter — live FAIL (57100+ MAP01 2.208 vs 4.167); BC 1b — FAIL на 3 картах 57000+.

🎯 ОСТАЛОСЬ / ДАЛЬШЕ
• Не проверялось: reserve vault 20 карт (маппинг v2map01..32 в eval_corticalloop_live.py готов, коммит c249500; прогон 20×24 батчами ~1.5–2 ч) и E0-clean на 102k.
• Опционально: tranche 2 от 204k с более сильным KL-якорем/низким lr и/или заморозкой fire/weapon-голов для возврата hits/shot на MAP01; либо остановиться на текущем деливерабле.
