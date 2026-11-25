# Демонстрационные видео этапа E9 / E4 (`artifacts/dm/e9_memory/`)

Видеозапись выполнена через `scripts/dm/dm_demo_video.py` (1280×720, 35 FPS: игровой экран + миникарта + вероятности 4 голов + лента памяти 512 нейронов + графики `agree` и `frags`). В `dm_demo_video.py` добавлена поддержка не-GRU ядер (`z=None`), `--no-memory`, `--no-teacher` и инференса на GPU (`pick_device()`); `src/doomagent/` не изменялся.

Примечание: из-за недерминированности CUDA/ViZDoom между воркерами `dm_eval.py` и одиночным прогоном `dm_demo_video.py` итоговые `frags / deaths` в видеоролике могут незначительно отличаться от пер-матчевого JSON при том же сиде, поэтому в таблице приведены оба значения.

| Файл | Карта | Сид | Длит. | Модель | Запись (`frags / deaths / agree`) | `dm_eval` JSON (`frags / deaths / items / path / stuck`) |
|---|---|---|---|---|---|---|
| `e9_map05_e5_gru_r3_s50002.mp4` | `MAP05` (OOD) | `50002` | 120 с | `runs/dm/e9/e9_gru_w128_r3.pt` (E5 до реформ) | `0 / 5` (`27%`) | `0 / 5 / 0 / 3484 / 0.188` |
| `e9_map05_il_rglru_r1_s50002.mp4` | `MAP05` (OOD) | `50002` | 120 с | `runs/dm/e9/e9_rglru_w128_g4a_r1.pt` (IL-база) | `3 / 5` (`17%`) | `2 / 5 / 5 / 19475 / 0.010` |
| `e9_map05_ppo_rglru_s50002.mp4` | `MAP05` (OOD) | `50002` | 120 с | `runs/dm/e9/ppo_e4_rglru/best.pt` (E4 PPO RG-LRU) | `3 / 4` (`8%`) | `6 / 6 / 4 / 24049 / 0.000` |
| `e9_map05_ppo_gru_s50002.mp4` | `MAP05` (OOD) | `50002` | 120 с | `runs/dm/e9/ppo_e4_gru/best.pt` (E4 PPO GRU) | `4 / 5` (`9%`) | `6 / 4 / 6 / 21262 / 0.000` |
| `e9_map05_ppo_rglru_nomem_s50002.mp4` | `MAP05` (OOD) | `50002` | 120 с | `runs/dm/e9/ppo_e4_rglru/best.pt --no-memory` | `0 / 6` (`3%`) | `0 / 2 / 2 / 9979 / 0.595` |
| `e9_demo_map05_compare_s50002.mp4` | `MAP05` (OOD) | `50002` | 45 с × 5 | `teacher` → `gru_w128_r3` → `rglru_r1` → `ppo_rglru` → `ppo_gru` | `1/0 → 0/2 → 0/2 → 2/2 → 0/3` | см. выше |
| `e9_map02_ppo_rglru_s50024.mp4` | `MAP02` (ID) | `50024` | 120 с | `runs/dm/e9/ppo_e4_rglru/best.pt` | `10 / 4` (`17%`) | `9 / 8 / 12 / 22534 / 0.000` |
| `e9_map02_ppo_gru_s50024.mp4` | `MAP02` (ID) | `50024` | 120 с | `runs/dm/e9/ppo_e4_gru/best.pt` | `10 / 6` (`14%`) | `7 / 5 / 7 / 16717 / 0.120` |
