🧭 КРАТКО О ПРОЕКТЕ · 15.12.2026, 22:15

🎯 ЦЕЛЬ ВЛАДЕЛЬЦА (зафиксирована): уровень учителя ±10%, желательно выше.
• E0-clean v2 primary 8 (seeds 80000+): teacher mean **7.25f** (4.5–11.5) → цель **6.53–7.98f** (preferred ≥7.98). Сейчас 204k+osc **4.333f** (60% учителя), gap до teacher−10% = +2.20f.
• Ориентиры v1: MAP01 13.25, MAP17 4.917, MAP23 7.917 (MAP31 8–14f). Reserve vault teacher mean 8.975f.
• План Phase 2: `reports/dm/V7_phase2_plan_2026-12-15.md`.

📈 ЧТО ИДЁТ СЕЙЧАС (тесты траектории Pilot A/B после 50k-пилотов)
• Идёт **50k-продолжение Pilot A с 53k** (PID 32672, `runs/dm/ppo_v7_pilotA_cont`, `--unfreeze-s1 nav_heads` S2 frozen, lr 1e-5, anchor к 53k β 0.05→0.02/45k, shaping/cluster/карты как A) → затем гейт ~78k/103k (total) на 59400+. Результатов пока нет.
• В очереди (автостарт после A-cont, один GPU): **50k-продолжение Pilot B с 53k** (`runs/dm/ppo_v7_pilotB_cont`, `nav_heads`+S2, lr 1e-5, anchor к 53k) → гейт ~78k/103k на 59400+.
• После обучений последовательно (≤9 eval-воркеров): гейты промежуточных **28k** чекпоинтов A и B на 59400+ (траектория 28k vs 53k).

📊 РЕЗУЛЬТАТЫ STAGE 0.3 (парно к 204k на свежих 59400+: 4.597f / 0 cat)
• Pilot A (`nav_heads`, S2 frozen, lr 2e-5, 53k): MAP01 4.625 (+0.167), MAP23 4.250 (**−0.958**), MAP31 3.875 (−0.250) → pooled **4.250 (−0.347f)**, CI95 парной Δ [−1.054,+0.359], 0 новых cat. FAIL по критериям, но статистически не значимо.
• Pilot B (`nav_heads`+S2, lr 1e-5, 53k): MAP01 4.792 (+0.333), MAP23 4.833 (**−0.375**), MAP31 4.042 (−0.083) → pooled **4.556 (−0.042f)**, CI95 [−0.769,+0.686]; h/s ≥ baseline на всех 3 картах, kd MAP23 3.00 vs 2.29, stuck MAP01/23 ниже, 0 новых cat. FAIL по критериям (нейтрально).
• Причина тестов траектории: 50k = 13 апдейтов, lr ещё не обнулён, prior_kl мал (A max 0.0035, B max 0.0063); в tranche 1 102k→204k дал +0.236f. Гипотеза transient-dip / слишком короткого пилота.

❌ STAGE 0.1/0.2 (done)
• Baseline 59400+ 204k+osc: 4.597f, 0 cat (MAP01 4.458, MAP23 5.208, MAP31 4.125).
• Mini-DAgger probe: NO-GO (согласие с teacher move 0.240 / turn 0.241; поиск 0.05–0.17; gear 48% шагов).

🧪 ДАЛЬШЕ
• Гейты 28k/продолжений A и B на 59400+; PASS = ≥204k+0.20 pooled, 0 новых cat, h/s ≥204k−10%, ни одна карта <204k−0.3.
• При FAIL обоих — LoRA r=8 на `swa` q/v + `aim_strip` conv или forced exploration/warp, без масштаба.
• Stage 1 (только после PASS): масштаб 300k–1M PPO tranche 100–200k, гейты 59500+/59600+. Stage 2: fresh seeds, E0-clean 80000+, reserve vault 20×24.

🏆 ТЕКУЩИЙ ДЕЛИВЕРАБЛ
• `runs/dm/triloop_ppo/step_00204k.pt` + clean-code + escape + STAY-latch k=12 + osc_latch_k=24 (`--mode stay_latch_osc`); rollback 602k (`step_00602k.pt`).
• Свежий 59000+ парно baseline: 4.597 vs 3.792 = +0.806f, 0 новых cat; E0-clean 80000+ (8×24=192): 4.333f / 0 cat vs 3.958f / 1 cat (+0.375f); MAP17 fresh 59300+: 4.833 vs 3.833 (+1.000f); cat 80010 вылечена osc_latch.
