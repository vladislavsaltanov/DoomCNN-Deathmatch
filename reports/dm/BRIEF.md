🧭 КРАТКО О ПРОЕКТЕ · 15.12.2026, 21:40

🎯 ЦЕЛЬ ВЛАДЕЛЬЦА (зафиксирована): уровень учителя ±10%, желательно выше.
• E0-clean v2 primary 8 (seeds 80000+): teacher mean **7.25f** (4.5–11.5) → цель **6.53–7.98f** (preferred ≥7.98). Сейчас 204k+osc **4.333f** (60% учителя), gap до teacher−10% = +2.20f.
• Ориентиры v1: MAP01 13.25, MAP17 4.917, MAP23 7.917 (MAP31 8–14f). Reserve vault teacher mean 8.975f.
• Полный план Phase 2: `reports/dm/V7_phase2_plan_2026-12-15.md`.

📈 ЧТО ИДЁТ СЕЙЧАС (Stage 0.3, Pilot B)
• Идёт **PPO Pilot B**: 50k шагов от 204k, `--unfreeze-s1 nav_heads --unfreeze-s2` (ядро loop/mem/map/w_nav; prox/route/tracker/aim_res и боевые головы заморожены; trainable 1 100 555/3 393 768), lr 1e-5, ANCHOR к 204k β 0.05→0.02/45k, shaping как в tranche 1 + cluster 0.01, 110 train-карт, seeds 100000+, `--no-eval`, ckpt 25k. Результатов пока нет; smoke 256 шагов PASS.

❌ STAGE 0.3 Pilot A — FAIL на гейте 59400+ (парно к 204k 4.597f/0cat)
• MAP01 4.625/0cat (Δ+0.167; h/s 0.688 vs 0.462), MAP23 4.250/0cat (**Δ−0.958**; kd 1.72 vs 2.29), MAP31 3.875/0cat (Δ−0.250) → pooled **4.250f (−0.347f)**, 0 новых cat. Нарушены pooled≥+0.20 и «ни одна карта <−0.3» → отклонён; обучение прошло стабильно (prior_kl max 0.0035, early_stop=0).

✅ STAGE 0.1 (done)
• 204k + `stay_latch_osc` на свежих **59400+** (MAP01/23/31×24): MAP01 4.458, MAP23 5.208, MAP31 4.125 → pooled **4.597f**, 0 cat (= 59000+).

❌ STAGE 0.2 (done) — mini-DAgger probe: NO-GO
• 4 deploy-матча 204k (4197 шагов): согласие student с teacher-метками move 0.240 / turn 0.241 (search 0.05–0.17, gear 48% шагов). Полный teacher-DAgger не запускаем.

🧪 ДАЛЬШЕ ПО ПЛАНУ (без масштаба до PASS)
• Гейт Pilot B на 59400+ парно к 204k (4.597f): PASS ≥+0.20f pooled, 0 новых cat, hits/shot ≥204k−10%, ни одна карта <204k−0.3f; abort prior_kl>0.05/early_stop/NaN/регрессия.
• Если B FAIL — LoRA r=8 на `swa` q/v + `aim_strip` conv или forced exploration/warp (короткий arm), без масштабных PPO.
• Stage 1 — только после PASS пилота: масштаб 300k–1M PPO по tranche 100–200k с гейтами 59500+/59600+; vision/proximity/fire/weapon заморожены.
• Stage 2 — финальные fresh seeds, E0-clean 80000+, reserve vault 20×24.

🏆 ТЕКУЩИЙ ДЕЛИВЕРАБЛ
• `runs/dm/triloop_ppo/step_00204k.pt` + clean-code + escape + STAY-latch k=12 + osc_latch_k=24 (`--mode stay_latch_osc`); rollback 602k (`step_00602k.pt`).
• Свежий 59000+ парно baseline: 4.597 vs 3.792 = +0.806f, 0 новых cat; E0-clean 80000+ (8×24=192): 4.333f / 0 cat vs 3.958f / 1 cat (+0.375f); MAP17 fresh 59300+: 4.833 vs 3.833 (+1.000f); cat 80010 вылечена osc_latch.
