🧭 КРАТКО О ПРОЕКТЕ · 15.12.2026, 20:00

🎯 ЦЕЛЬ ВЛАДЕЛЬЦА (зафиксирована): уровень учителя ±10%, желательно выше.
• E0-clean v2 primary 8 (seeds 80000+): teacher mean **7.25f** (4.5–11.5) → цель **6.53–7.98f** (preferred ≥7.98). Сейчас 204k+osc **4.333f** (60% учителя), gap до teacher−10% = +2.20f.
• Ориентиры v1: MAP01 13.25, MAP17 4.917, MAP23 7.917 (MAP31 8–14f). Reserve vault teacher mean 8.975f.
• Полный план Phase 2: `reports/dm/V7_phase2_plan_2026-12-15.md` (закоммичен `657351c`).

📈 ЧТО ИДЁТ СЕЙЧАС (Stage 0.1)
• Идёт paired baseline 204k + `stay_latch_osc` на свежих **59400+** (MAP01/23/31×24, 9 воркеров) — эталон для будущих пилотов; результатов пока нет.

🧪 ЧТО ДАЛЬШЕ ПО ПЛАНУ (строго по этапам, без масштаба до PASS)
• 0.2 **Mini-DAgger probe** (2–3 train-карты): запись deploy-states 204k, teacher-лейблы, измерить learnability/privileged gap по режимам; GO только при реальном headroom; DAgger — только failure-state/aux к RL с якорями, не standalone SFT.
• 0.3 **Два 50k PPO-пилота от 204k** (свежий оптимизатор, ANCHOR к 204k β 0.05→0.02/45k, shaping как в tranche 1, 110 train-карт, seeds 100000+, `--no-eval`, ckpt 25k):
  - Pilot A: `--unfreeze-s1 nav_heads` (move/turn-головы + value; fire/weapon, vision, proximity, S2 заморожены), lr 2e-5;
  - Pilot B: `--unfreeze-s1 nav_heads --unfreeze-s2` (ядро loop/mem/map/w_nav, prox/route/tracker/aim_res и боевые головы заморожены), lr 1e-5;
  - гейт 59400+ парно к 204k: PASS ≥+0.20f pooled, 0 новых cat, hits/shot ≥204k−10%, ни одна карта <204k−0.3f; abort при prior_kl>0.05/early_stop/NaN/регрессии.
• Stage 1 — только после PASS пилота: масштаб 300k–1M PPO по tranche 100–200k с гейтами 59500+/59600+, levers по одному (длинный RL, forced exploration/warp как E6c, DAgger-aux, LoRA r=8 на swa q/v + aim_strip conv); vision/proximity/fire/weapon заморожены.
• Stage 2 — финальные fresh seeds, E0-clean 80000+, reserve vault 20×24.

🏆 ТЕКУЩИЙ ДЕЛИВЕРАБЛ
• `runs/dm/triloop_ppo/step_00204k.pt` + clean-code + escape + STAY-latch k=12 + osc_latch_k=24 (`--mode stay_latch_osc`); rollback 602k (`step_00602k.pt`).
• Свежий 59000+ парно baseline: 4.597 vs 3.792 = +0.806f, 0 новых cat; E0-clean 80000+ (8×24=192): 4.333f / 0 cat vs 3.958f / 1 cat (+0.375f); MAP17 fresh 59300+: 4.833 vs 3.833 (+1.000f); cat 80010 вылечена osc_latch.
