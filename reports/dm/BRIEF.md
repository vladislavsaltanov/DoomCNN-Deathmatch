🧭 КРАТКО О ПРОЕКТЕ · 16.12.2026, 08:00

🎯 ЦЕЛЬ ВЛАДЕЛЬЦА: уровень учителя ±10%, желательно выше.
• E0-clean v2 primary 8 (seeds 80000+): teacher mean **7.25f** (4.5–11.5) → цель **6.53–7.98f**. Текущий 204k+osc **4.333f** (60% учителя), gap до teacher−10% = +2.20f.
• Ориентиры v1: MAP01 13.25, MAP17 4.917, MAP23 7.917 (MAP31 8–14f). Reserve vault teacher mean 8.975f.
• План Phase 2: `reports/dm/V7_phase2_plan_2026-12-15.md`; продолжение: транш-2+warp (решение по двум субагентам, коммит `2e0fe45`).

📈 ЧТО ИДЁТ СЕЙЧАС: PPO транш-2+warp (PID 27992, `runs/dm/ppo_v7_t2warp`)
• 204 800 шагов от 204k, рецепт транш-1 (`--unfreeze-s1 heads --unfreeze-s2`, lr 3e-5, β 0.05→0.01/150k, ANCHOR к 204k, shaping explore 0.05/region 0.05 region-once/item 0.03/weapon 0.10 + cluster 0.01, 110 train-карт, collector-seed 300000) + **`--warp-p 0.5`**; ckpt 102k/204k, `--no-eval`. Обучение идёт, результатов пока нет; smoke 256 шагов PASS.
• Kill: `prior_kl` к 204k >0.06 устойчиво/>0.09 разово, early_stop/NaN, train stuck >5%, prior_kl <0.008–0.015 к 25k.
• Первый гейт: чекпоинт ~102k на свежих **59500+ n=144** (MAP01/23/31 ×48): PASS ≥+0.40f pooled, 0 новых cat/bad30, ни одна карта <−0.3f, h/s ≥−10%. При PASS — гейт 204k на свежем 59600+ (baseline заново).

📊 BASELINE 59500+ (n=144, 204k+`stay_latch_osc`): MAP01 4.458, MAP23 4.896, MAP31 3.771 → **pooled 4.375f**, 0 cat, h/s 0.668.
• Для справки 59000+/59400+ (n=24/карта): pooled 4.597f.

📉 ЗАКРЫТЫЕ ЭТАПЫ
• Trajectories A/B (59400+, n=72/точка, baseline 4.597): A 28k 4.292 (−0.306), 53k 4.250 (−0.347), 106k 3.792 (−0.806, значимо); B 28k 4.000 (−0.597, new bad30 59405), 53k 4.556 (−0.042), 106k 4.347 (−0.250). Ни одна точка не выше baseline → «50k мало/transient-dip» закрыт; 59400+ seen.
• Mini-DAgger probe: NO-GO (согласие с teacher move 0.240/turn 0.241; поиск 0.05–0.17; gear 48% шагов).
• Уроки: LoRA/aim_strip/DAgger сейчас не включаем; узкое место — поиск/навигация (Nav-Oracle +4–5.5f), стрельба не лимитер (h/s растёт без роста фрагов).

🏆 ТЕКУЩИЙ ДЕЛИВЕРАБЛ
• `runs/dm/triloop_ppo/step_00204k.pt` + clean-code + escape + STAY-latch k=12 + osc_latch_k=24 (`--mode stay_latch_osc`); rollback 602k (`step_00602k.pt`).
