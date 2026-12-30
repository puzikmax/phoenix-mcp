# npu-rag-mcp — результаты и замеры

> Каждое число — с квалификаторами: verify-режим (`ones`/`full`, strict), scale mode,
> форма `(M, K, N)` и тайлинг, kernel-only vs e2e, медиана ≥3 запусков + p90.
> Протокол — в `PLAN.md` и в `npu/AGENTS.md`.

## Этап 1 — лексический MCP (CPU, без моделей)

Замеры на корпусе соседнего репозитория `../npu` (Windows 11, fastflow Python 3.13.1):

| Метрика | Значение | Условия |
|---|---|---|
| Полная индексация | 0.27 с | 129 файлов, 658 чанков, 1.9 МБ текста; `git ls-files`, исключены `third_party`, `build*`, бинарники |
| `rag_search` (latency) | 0.3–1.0 мс | BM25 FTS5, k=3, тёплый кэш |
| Инкрементальный рескан | < 50 мс | без изменённых файлов |

Инструменты проверены в OpenCode V2 (MCP `npu-rag`, `protocol: legacy`): `rag_status`,
`rag_search`, `rag_index`; 22 unit/smoke-теста проходят.

## Этап 2.1 — батчевый int8 GEMM на NPU

- **Артефакт:** `engine/kernels/gemm_i8_batched.py` (xclbin + insts под XRT 6-аргументный
  ABI: `opcode, instr, ninst, A, B, C`), рантайм — `npu_xdna_bridge` (исторически
  скопирован из `../npu`, теперь вендорен в `engine/third_party/npu_xdna`),
  собранный в `engine/build/win` → `engine/build/win/Release/gemm_bench.exe`.
- **Железо/сборка:** Windows 11, Ryzen 7 8700G, AMD Phoenix NPU (XDNA1/AIE2);
  сборка кернелов в fastflow (`aie.iron`) с `$env:NPU_RUNTIME='xrt'`;
  запуск и замеры — нативный Windows/XRT.
- **Операция:** `C[M,N] (int32) = A[M,K] (int8) × W[N,K]ᵀ (int8)`, веса row-major `[N,K]`.
  Тайлинг всех замеров ниже: **`m=64, n=32, k=64`** (C-тайл 8 КБ в L1, A 4 КБ ×2, B 2 КБ ×2;
  `ObjectFifo` depth=2 = double-buffering A/B). Исключение — строка сравнения `n=64`.
- **Верификация (до замеров):** полная матрица `M×N` против int64 CPU-эталона,
  `verify=strict` (exact int32), два прогона на каждый кернел:
  `scale_mode=ones` (A=B=1, структурный тест адресации/ABI) и `scale_mode=full`
  (A,B ∈ [-127,127], реальный масштаб int8). У всех 12 standalone-кернелов (M=64/256/512):
  **exact, `max_abs_diff=0`** (int8→int32 целочисленный, ошибок округления нет).
- **Замеры:** 3 warmup + 30 итераций; kernel-only = XRT `start()+wait()` (`gr.npu_ms`);
  e2e = весь вызов `npu_xdna_dev_ctx_run` (копия A, BO sync TO_DEVICE, запуск, sync
  FROM_DEVICE, копия C). В таблицах — медиана и p90 (nearest-rank) в мс, `scale_mode=full`.
  Разброс между повторными запусками ~3–5%.

### Формы `multilingual-e5-small`, одиночный запрос (M=64, тайлинг 64×64×32)

| Слой | Форма (M,K,N) | kernel-only med / p90, мс | e2e med / p90, мс | TOPS (med) | Активных ядер |
|---|---|---|---|---|---|
| QKV fused | (64, 384, 1152) | 0.1380 / 0.1462 | 0.1624 / 0.1727 | 0.41 | 16 |
| O | (64, 384, 384) | 0.1216 / 0.1267 | 0.1313 / 0.1408 | 0.16 | 12 (3 колонки) |
| FFN up | (64, 384, 1536) | 0.1431 / 0.1536 | 0.1791 / 0.1915 | 0.53 | 16 |
| FFN down | (64, 1536, 384) | 0.1429 / 0.1548 | 0.1592 / 0.1732 | 0.53 | 12 (3 колонки) |

Сумма медиан 4 GEMM на слой: **0.546 мс** → 12 слоёв ≈ **6.55 мс kernel-only**
(сумма раздельных замеров, не замер полного форварда; ~105 µs dispatch floor
доминирует на каждой форме).

### Формы `multilingual-e5-small`, батч индексации (M=256, тайлинг 64×64×32)

| Слой | Форма (M,K,N) | kernel-only med / p90, мс | e2e med / p90, мс | TOPS (med) |
|---|---|---|---|---|
| QKV fused | (256, 384, 1152) | 0.2785 / 0.2860 | 0.3572 / 0.3743 | 0.81 |
| O | (256, 384, 384) | 0.2030 / 0.2167 | 0.2386 / 0.2585 | 0.37 |
| FFN up | (256, 384, 1536) | 0.2865 / 0.2967 | 0.3822 / 0.4018 | 1.05 |
| FFN down | (256, 1536, 384) | 0.3020 / 0.3109 | 0.3471 / 0.3561 | 1.00 |

Сумма медиан на 256-токенный батч: **1.070 мс** → 12 слоёв ≈ **12.84 мс kernel-only**.

### Формы `multilingual-e5-small`, крупный батч (M=512, тайлинг 64×64×32)

| Слой | Форма (M,K,N) | kernel-only med / p90, мс | e2e med / p90, мс | TOPS (med) |
|---|---|---|---|---|
| QKV fused | (512, 384, 1152) | 0.4495 / 0.4555 | 0.5914 / 0.6213 | 1.01 |
| O | (512, 384, 384) | 0.3192 / 0.3259 | 0.3788 / 0.3922 | 0.47 |
| FFN up | (512, 384, 1536) | 0.4815 / 0.4919 | 0.6594 / 0.6918 | 1.25 |
| FFN down | (512, 1536, 384) | 0.5133 / 0.5227 | 0.5928 / 0.6128 | 1.18 |

Сумма медиан на 512-токенный батч: **1.764 мс** → 12 слоёв ≈ **21.16 мс kernel-only**.

### Сравнение тайлинга N (FFN up, M=256, K=384, N=1536)

| Тайлинг | Раскладка n-тайлов | kernel-only med / p90, мс | e2e med / p90, мс | TOPS (med) |
|---|---|---|---|---|
| 64×64×32 | 48 тайлов = 3 на ядро (16 ядер) | **0.2865 / 0.2967** | **0.3822 / 0.4018** | 1.05 |
| 64×64×64 | 24 тайла = 2 на ядро на 8 ядрах, 1 на 8 | 0.3288 / 0.3371 | 0.4264 / 0.4513 | 0.92 |

Вывод: при `N=1536` (N/4=384) `tile_n=32` быстрее на ~13%, потому что 48 тайлов
делятся на 16 ядер ровно (3/ядро), а 24 тайла дают дисбаланс 2:1. `tile_n` выбирать
по балансу `N/tile_n mod 16`, а не только по делимости N/4.

## Ограничение WDDM: лимит `hw_context` и цена переключения (`ctx_probe`)

Попытка держать по одному `dev_ctx` (своему xclbin) на каждую форму e5-small упёрлась
в лимит WDDM и высокую цену переключения контекстов. Замер `engine/build/win/Release/ctx_probe.exe
--kernels-dir engine/build/kernels --limit 14 --alt 48 --m 64` (standalone-кернелы M=64,
тайлинг 64×64×32):

- создаются **только 5 `hw_context`**; 6-й падает с
  `dev_ctx_create: Failed to create context virtual (0xc01e0009)`;
- 48 запусков (12 «слоёв» по 4 формы QKV→O→UP→DOWN), переключая 4 разных контекста:
  **med 1.475 мс/launch**, сумма `npu_ms` = **63.06 мс** (суммарно wall 64.38 мс);
- те же 48 запусков на **одном** контексте (ctx 0, форма QKV):
  **med 0.158 мс/launch**, сумма `npu_ms` = **7.97 мс** (wall 9.10 мс).

Вывод: альтернация разных xclbin-контекстов добавляет ~**1.3 мс на запуск** (в ~9 раз
дороже самого короткого GEMM), а 4 формы × 3 M-варианта в лимит 5 контекстов не
помещаются. Поэтому демон переведён на **один PDI и один `hw_context`** (ниже), с
выбором per-mode instruction BO на каждый запуск; 6-аргументный ABI ядра сохранён.

## Этап 2.2 — единый PDI-кернел на одном `hw_context` (`gemm_i8_unified.py`)

- **Артефакты:** `engine/build/kernels/gemm_i8_e5u_64x64x32.xclbin` (227 429 Б) +
  12 потоков инструкций `gemm_i8_e5u_m00.bin` … `m11.bin` (1 996–24 080 Б).
  Сборка: `& "$HOME\fastflow\Scripts\python.exe" engine\kernels\build_kernels.py --kind unified`
  (`NPU_RUNTIME=xrt`; 12 компиляций `MODE=0..11`, одна на ~2 с).
- **Режимы:** `MODE = variant*4 + shape`, варианты `M ∈ {64,256,512}`, формы
  QKV(384,1152), O(384,384), UP(384,1536), DOWN(1536,384). Тайлинг прежний:
  **m=64, k=64, n=32**, 16 ядер (4 колонки × 4 ряда), N-страйпинг.
- **Устройство:** worker-граф одинаков для всех MODE (все 4 колонки × 4 ряда FIFO
  всегда инстанцированы); в каждом воркере статический план активных для него режимов
  (`n_tiles`, `M_div_m`, `K_div_k`). Host-последовательность пишет `MODE` в
  `ctrl_buf` (RTP `Buffer(use_write_rtp=True)`), снимает `WorkerRuntimeBarrier`, затем
  воркеры последовательно проверяют `arith.cmpi(eq, mode, mi)` + `if_`; неактивные
  колонки (например, col3 для O/DOWN) пропускают тело. Host sequence/taps/A_ty/B_ty/C_ty
  зависят от MODE и кодируются в per-mode `.bin`; worker PDI у всех 12 компиляций
  обязан быть идентичен — `build_kernels.py` проверяет, что xclbin-файлы отличаются
  только метаданными (UniqueID/TimeStamp/UUID/дайджесты секций, ≤512 байт; факт. 63–70 Б)
  и валит сборку при расхождении PDI.
- **Драйвер:** `engine/src/npu_ctx.{h,cpp}` — engine-local XRT-обёртка (один
  `xrt::device(0)`, один `xclbin`, один `hw_context`, `kernel` `MLIR_AIE`; A/B/C и
  per-mode instr BO; 6 аргументов `(0 opcode=3, 1 instr BO, 2 ninst, 3 A, 4 B, 5 C)`;
  ABI ядра строго ≤ 6 buffer args сохранён). Ядро перезаписывает **весь** `C[M,N]`
  (каждый активный core обнуляет L1-аккумулятор, копит по K и сливает C-DMA; тайлы
  покрывают все M×N), поэтому C предварительно не обнуляется и не синкается TO_DEVICE.
- **Верификация (`engine/tools/unified_bench.cpp`):** для **всех 12 режимов** — два
  прогона до тайминга, полная матрица `M×N` против int64 CPU-эталона, `verify=strict`:
  - `scale_mode=ones` (A=B=1): exact, `max_abs_diff=0` на всех 12 режимах;
  - `scale_mode=full` (A,B ∈ [-127,127], случайные seed=42): exact, `max_abs_diff=0`
    на всех 12 режимах (от 24 576 до 786 432 элементов на режим).
- **Тайминг единого кернела** (`unified_bench --iters 30 --warmup 3 --seed 42`, один
  `hw_context`, `create_ms=38.3`; kernel-only = `run.start()+wait()`, e2e = весь
  `NpuUnifiedCtx::run`: копия A, BO sync, launch, wait, sync+копия C):

| MODE | Слой | Форма (M,K,N) | kernel-only med / p90, мс | e2e med / p90, мс | TOPS (med) |
|---|---|---|---|---|---|
| 0 | QKV | (64, 384, 1152) | 0.1496 / 0.1512 | 0.1639 / 0.1668 | 0.38 |
| 1 | O | (64, 384, 384) | 0.1317 / 0.1428 | 0.1414 / 0.1506 | 0.14 |
| 2 | UP | (64, 384, 1536) | 0.1557 / 0.1653 | 0.1745 / 0.1870 | 0.48 |
| 3 | DOWN | (64, 1536, 384) | 0.1564 / 0.1599 | 0.1678 / 0.1724 | 0.48 |
| 4 | QKV | (256, 384, 1152) | 0.2945 / 0.3023 | 0.3349 / 0.3472 | 0.77 |
| 5 | O | (256, 384, 384) | 0.2130 / 0.2185 | 0.2325 / 0.2419 | 0.35 |
| 6 | UP | (256, 384, 1536) | 0.3072 / 0.3143 | 0.3583 / 0.3719 | 0.98 |
| 7 | DOWN | (256, 1536, 384) | 0.3079 / 0.3224 | 0.3448 / 0.3579 | 0.98 |
| 8 | QKV | (512, 384, 1152) | 0.4701 / 0.4808 | 0.5575 / 0.5690 | 0.96 |
| 9 | O | (512, 384, 384) | 0.3225 / 0.3402 | 0.3603 / 0.3774 | 0.47 |
| 10 | UP | (512, 384, 1536) | 0.4918 / 0.5026 | 0.5971 / 0.6146 | 1.23 |
| 11 | DOWN | (512, 1536, 384) | 0.5138 / 0.5215 | 0.5730 / 0.5853 | 1.18 |

Тайлинг всех строк — 64×64×32. Kernel-only единого кернела на 0–9% медленнее
standalone-сборки (M=64: +8–9%, M=256: +2–7%, M=512: +0–5%) из-за чтения RTP-режима
и цепочки из 12 сравнений `mode == mi` в воркерах; e2e сопоставим или ниже (драйвер не
обнуляет и не синкает C). Общий итог: один контекст, нет налога ~1.3 мс/launch.

### Стоимость переключения режимов внутри одного `hw_context`

`unified_bench` сравнивает латентность каждого режима, замеренную в переключающей
последовательности, с его же медианой в режиме «только этот режим» (section 2):

| Сценарий | Запусков | kernel-only Δ (mean / max), мс | e2e Δ (mean / max), мс |
|---|---|---|---|
| Цикл 0..11 (180 запусков) | 180 | **+0.0013 / −0.0106** | **+0.0018 / +0.0124** |
| Порядок слоёв e5: 3 варианта × 12 слоёв × (QKV,O,UP,DOWN) × 3 повтора | 432 | **−0.0002 / −0.0119** | **+0.0001 / +0.0083** |

Вывод: переключение per-mode instruction BO и weight BO внутри одного `hw_context`
стоит ≈0 (< 0.01 мс, в пределах шума) — против ~1.3 мс на переключение разных
`hw_context` (выше).

## Этап 2.2 — демон `npu-encoder` и forward `multilingual-e5-small`

- **Демон:** `engine/build/win/Release/npu-encoder.exe --port 17653` (HTTP 127.0.0.1;
  `GET /health`, `POST /embed`, `POST /shutdown`; `/search` и `/rerank` пока 501-заглушки).
  Состав: C++17, `src/npu_ctx.cpp` (один `hw_context`), `src/e5.cpp` (safetensors +
  квантизация весов + host-forward), `src/http.cpp`, `src/json.cpp`, `src/main.cpp`.
- **`/health` после загрузки:** `contexts=1`, `modes=12`, `instr_streams=12`,
  `weight_bos=48`, `weight_bytes=21233664` (12 слоёв × 4 формы int8-матриц QKV/O/UP/DOWN
  в BO с `group_id(4)`), `m_variants=[64,256,512]`, `init_ms=126.0–133.2` (загрузка
  `model.safetensors` 470.6 МБ, per-channel квантизация весов, создание контекста и
  загрузка 48 BO; host-копии int8-весов после загрузки освобождаются).
- **Семантика forward:** веса — симметричный int8 per-output-channel; активации —
  симметричный int8 per-row (`q=round(x/(amax/127))`, `scale=amax/127`);
  эпилог на хосте: `out = acc(int32) * a_scale * w_scale + bias(fp32)`.
  На хосте также embeddings (word+pos+token_type, embedding LayerNorm),
  bidirectional multi-head self-attention с маской pad (12 голов × 32),
  attention-output LayerNorm, erf-GELU, FFN-residual LayerNorm, mean-pooling по
  реальным токенам и L2-нормализация. Матмулы слоёв — только на NPU (`/embed` не
  использует CPU-матмулы, кроме внимания/норм по плану первого движка).
  Префиксы `query: `/`passage: ` и токенизация — на стороне Python (fastflow,
  `tokenizers`), демон принимает только `input_ids`.
- **Батчевая упаковка в демоне:** жадные группы с `count*S ≤ 512`, `S = max len` группы,
  `R = count*S`; выбирается минимальный M-вариант ≥ R; строки A дополняются нулями до M.
  Внимание и пулинг считаются только по реальным токенам, pad-строки в пулинг не входят.
- **Верификация (`engine/tools/verify_e5.py`):** numpy fp32-эталон (без torch),
  `min_cos` порог 0.99; 10 одиночных последовательностей (3 query, 7 passage; 12–167
  токенов), 20 POST `/embed`:

| Проверка | Результат |
|---|---|
| Cosine (engine vs fp32), min по 10 входам | **0.998797** (диапазон 0.998797–0.999380, порог 0.99) |
| Max abs diff (engine vs fp32) | 0.005582–0.008124 |
| Batch vs single (10 последовательностей одним `/embed`) | min cosine **1.00000000** |
| Retrieval ordering (3 query → 7 passage) | top-1 совпал **3/3**, точный порядок 2/3 |
| Итог | **PASS** |

- **Латентность `/embed`** (`engine/tools/bench_e5_http.py --iters 20 --warmup 3`,
  один тёплый демон; медиана / p90 в мс; `client` — round trip Python+HTTP,
  `total` — время `E5Model::embed` в демоне, `npu` — суммарное `start()+wait()` по всем
  GEMM запроса, `host` = total − npu; HTTP-сериализация и Python-клиент в `total` не входят):

| Случай | Токенов / упаковка | client med / p90 | total med / p90 | npu med / p90 | host med / p90 |
|---|---|---|---|---|---|
| Одиночный query | 12 → M=64, 48 GEMM | 15.29 / 25.18 | 10.91 / 11.12 | 7.40 / 7.59 | 3.51 / 3.61 |
| Одиночный passage | 36 → M=64, 48 GEMM | 31.26 / 32.57 | 17.77 / 18.07 | 7.59 / 7.67 | 10.20 / 10.33 |
| Одиночный длинный passage | 167 → M=256, 48 GEMM | 109.52 / 110.97 | 95.31 / 96.05 | 13.69 / 13.84 | 81.58 / 82.33 |
| Батч 10 mixed (3 query + 7 passage) | 10×S=167 → 5 групп (2×167=334 → M=512), 240 GEMM | 206.00 / 216.17 | 190.26 / 199.88 | 35.38 / 35.83 | 154.85 / 164.10 |

  Комментарий: на коротком запросе NPU-часть ~7.4 мс (48 запусков × ~0.15 мс) и
  сопоставима с host-эпилогами/нормами; на длинных последовательностях и батче
  доминирует host-attention O(L²) (81.6 мс на 167 токенов; в батче 5 групп × 2 seq),
  что допустимо для первого движка (по плану attention/нормы на хосте) и является
  первым кандидатом на оптимизацию (SIMD/AVX2 attention или отдельный NPU-кернел).

## Этап 2.3 — `Qwen3-Embedding-0.6B`

### Кернел `gemm_i8_qwen3.py` (единый PDI, 12 режимов; ныне объединён в `gemm_i8_unified.py --preset qwen3-embedding-0.6b`)

- **Артефакты:** `engine/build/kernels/gemm_i8_q3u_64x64x32.xclbin` (298 725 Б) +
  `gemm_i8_q3u_m00.bin` … `m11.bin` (2 880–66 704 Б). Сборка:
  `$env:NPU_RUNTIME='xrt'; & "$HOME\fastflow\Scripts\python.exe" engine\kernels\build_kernels.py --preset qwen3-embedding-0.6b --kind unified`
  (12 компиляций `MODE=0..11`; worker PDI одинаков, различия метаданных ≤512 Б, факт. 69 Б).
- **Режимы:** `MODE = vi*4 + shape`, `M ∈ {64,256,512}`, формы
  QKV(1024,4096), O(2048,1024), GATEUP(1024,6144), DOWN(3072,1024);
  QKV — строки `[Q(2048); K(1024); V(1024)]` (16 q-голов × 8 kv-голов × 128),
  GATEUP — `[gate(3072); up(3072)]`.
- **Тайлинг:** `m=64, k=64, n=32`, 16 ядер (4×4), N-страйпинг.
  Вариант `n=64` переполнил память программы воркера AIE на 432 Б даже с `-O1`;
  `n=32` даёт `N/n = 128/32/192/32` — кратно 16 ядрам для всех четырёх форм.
- **Верификация до тайминга** (`unified_bench --preset qwen3`, полная матрица `M×N`
  против int64 CPU-эталона, `verify=strict`): все 12 режимов в `scale_mode=ones` (A=B=1)
  и `scale_mode=full` (A,B ∈ [-127,127]) — **exact, `max_abs_diff=0`**
  (от 65 536 до 3 145 728 элементов на режим).
- **Тайминг** (`unified_bench --preset qwen3 --iters 30 --warmup 3 --seed 42`, один
  `hw_context`, `create_ms=38.3`; kernel-only = `start()+wait()`, e2e = весь
  `NpuUnifiedCtx::run` с копиями A/C и BO sync):

| MODE | Слой | Форма (M,K,N) | kernel-only med / p90, мс | e2e med / p90, мс | TOPS (med) |
|---|---|---|---|---|---|
| 0 | QKV | (64, 1024, 4096) | 0.3718 / 0.3802 | 0.4106 / 0.4237 | 1.44 |
| 1 | O | (64, 2048, 1024) | 0.2412 / 0.2470 | 0.2604 / 0.2675 | 1.11 |
| 2 | GATEUP | (64, 1024, 6144) | 0.4772 / 0.4849 | 0.5323 / 0.5446 | 1.69 |
| 3 | DOWN | (64, 3072, 1024) | 0.2955 / 0.3090 | 0.3175 / 0.3339 | 1.36 |
| 4 | QKV | (256, 1024, 4096) | 1.1167 / 1.1393 | 1.2636 / 1.3072 | 1.92 |
| 5 | O | (256, 2048, 1024) | 0.6102 / 0.6793 | 0.6673 / 0.7475 | 1.76 |
| 6 | GATEUP | (256, 1024, 6144) | 1.5422 / 1.6060 | 1.7446 / 1.8186 | 2.09 |
| 7 | DOWN | (256, 3072, 1024) | 0.8839 / 0.9104 | 0.9520 / 1.0002 | 1.82 |
| 8 | QKV | (512, 1024, 4096) | 2.1233 / 2.1984 | 2.4136 / 2.4953 | 2.02 |
| 9 | O | (512, 2048, 1024) | 1.0906 / 1.1344 | 1.2038 / 1.2457 | 1.97 |
| 10 | GATEUP | (512, 1024, 6144) | 3.0133 / 3.1039 | 3.4478 / 3.5310 | 2.14 |
| 11 | DOWN | (512, 3072, 1024) | 1.6870 / 1.7347 | 1.8196 / 1.8763 | 1.91 |

  Сумма медиан 4 форм на слой: 1.386 мс (M=64), 4.153 мс (M=256), 7.914 мс (M=512);
  28 слоёв ≈ 38.8 / 116.3 / 221.6 мс kernel-only (совпадает с `npu_ms` демона ниже).
- **Смена режимов** (тот же `unified_bench`, сравнение с индивидуальными медианами):
  цикл 0..11 (180 запусков): kernel-only Δ mean **−0.0007** / max −0.0186 мс,
  e2e mean **+0.0020** / max +0.0142 мс; порядок слоёв Qwen3 `(QKV,O,GATEUP,DOWN)` ×
  3 M-варианта × 3 повтора (432 запуска): kernel-only mean **−0.0007** / max −0.0153,
  e2e mean **+0.0015** / max −0.0154 мс. Налог переключения ≈0.

### Демон и forward `Qwen3-Embedding-0.6B`

- **Авто-детект модели:** `src/embed.{h,cpp}` читает `config.json` (`model_type`:
  `bert` → `E5Model`, `qwen3` → `Qwen3Model`); интерфейс `EmbeddingModel` общий для
  демона (`/embed` отдаёт `dim=1024` для Qwen3). Qwen3: 28 слоёв, hidden 1024,
  FFN 3072, 16 q-голов / 8 kv-голов, head_dim 128, RMSNorm eps 1e-6, RoPE theta 1e6,
  SwiGLU, causal GQA, last-token pooling, L2-нормализация.
- **Загрузка и BO:** BF16 safetensors (1.19 ГБ) декодируется на лету; веса 4 форм ×
  28 слоёв = **112 int8 BO**, 440 401 920 Б (~440 МБ) на одном `hw_context`;
  `/health`: `modes=12`, `instr_streams=12`, `contexts=1`, `weight_bos=112`,
  `init_ms=1656.9–1718.8` (хост-копии весов после загрузки освобождаются).
- **Семантика:** веса — int8 per-output-channel, активации — int8 per-row,
  эпилог `acc * a_scale * w_scale` в fp32; на хосте также RMSNorm, per-head Q/K RMSNorm,
  RoPE (rotate-half), AVX2 causal GQA attention, SwiGLU, residual, финальный RMSNorm,
  last-token pooling. Переменные последовательности пакуются подряд без pad-токенов
  (`R = ΣL`, минимальный M-вариант ≥ R); для Qwen3 токенизатор добавляет
  `<|endoftext|>` (151643), last-token берётся по последнему реальному токену.
  Query-префикс берётся из `config_sentence_transformers.json`
  (`Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:`,
  без дополнительного пробела — совпадает с примером модели); документы без префикса.
- **Верификация** (`engine/tools/verify_qwen3.py`, numpy fp32-эталон `qwen3_reference.py`):
  12 последовательностей (4 query, 8 passage; 8–123 токена), порог `min_cos=0.95`:

| Проверка | Результат |
|---|---|
| Cosine (engine int8 vs fp32), min по 12 входам | **0.965879** (диапазон 0.965879–0.989280) |
| Max abs diff (engine vs fp32) | 0.018360–0.039273 |
| Batch (12 последовательностей одним `/embed`) vs single | min cosine **1.00000000** |
| Retrieval top-1 (4 query → 8 passage) | совпал **4/4**, точный порядок 2/4 |
| Сверка fp32-эталона с примером из model card | 0.7646 / 0.1414 / 0.1355 / 0.6000 — совпало (<5e-4) |
| Итог | **PASS** |

  Примечание: потеря точности относительно fp32 почти полностью от per-row int8
  квантизации активаций (numpy-эмуляция: только int8-веса — cosine 0.998+; только
  int8-активации — 0.964–0.980). Веса int8 per-channel почти не влияют. Retrieval-качество
  сохраняется (разрыв релевантных и нерелевантных пар ~0.5–0.6 против шума ~0.02–0.03);
  при необходимости точность можно поднять сглаживанием активаций без смены ABI кернела.
- **Латентность `/embed`** (`engine/tools/bench_qwen3_http.py --iters 20 --warmup 3`,
  один тёплый демон; медиана / p90 в мс; `client` — HTTP round trip Python+JSON,
  `total` — время `Qwen3Model::embed`, `npu` — сумма `start()+wait()` по 112 GEMM,
  `host` = total − npu, включая копии/синки BO, эпилоги, нормы, квантизацию и attention):

| Случай | Токенов / упаковка | client med / p90 | total med / p90 | npu med / p90 | host med / p90 |
|---|---|---|---|---|---|
| Одиночный query | 27 → M=64, 28×4 GEMM | 90.95 / 91.99 | 76.28 / 77.38 | 39.23 / 39.38 | 37.06 / 37.97 |
| Одиночный passage | 31 → M=64 | 95.43 / 96.42 | 81.41 / 83.03 | 39.36 / 39.60 | 42.05 / 43.48 |
| Одиночный длинный passage | 123 → M=256 | 328.18 / 330.15 | 313.53 / 315.80 | 118.82 / 119.43 | 194.73 / 196.47 |
| Длинный документ | 403 → M=512 | 1219.31 / 1227.67 | 1206.08 / 1213.11 | 224.83 / 226.15 | 981.18 / 987.27 |
| Батч 12 mixed | 402 токена, одна группа M=512 | 788.38 / 791.90 | 771.33 / 773.39 | 223.61 / 224.73 | 547.37 / 549.21 |

  Комментарий: NPU-часть линейна по M-варианту (38.8 / 116.3 / 221.6 мс по сумме
  замеров кернела, в демоне +синки). Host-часть на коротких входах ~37–42 мс (эпилоги,
  квантизация, копии C 4–6 МБ × 4 × 28), на одном длинном 403-токенном документе
  доминирует causal attention O(L²) (981 мс); при том же суммарном числе токенов батч из
  12 коротких последовательностей тратит host 547 мс, т.к. ΣL² в ~7 раз меньше.
  `client − total` ~14–17 мс — JSON-сериализация 1024-мерных векторов и HTTP-клиент.

### Самодостаточность (без `../npu`)

- `engine/third_party/xrt/` — заголовки XRT, `xrt_coreutil.lib/.def/.dll`;
  `engine/third_party/npu_xdna/` — исходники `xdna_bridge`, `npu_weight_registry`,
  `gguf_reader`, `prepack`, нужные заголовки. `CMakeLists.txt` использует только
  `XRT_ROOT`/`NPU_XDNA_ROOT` внутри репозитория; `POST_BUILD` копирует
  `xrt_coreutil.dll` в каталог каждого `.exe`.
- Проверено без путей `../npu` и с минимальным `PATH` (только системные каталоги Windows,
  `%SystemRoot%\System32;%SystemRoot%`) — `npu-encoder` грузит e5 (121 мс) и Qwen3 (1.66 с),
  `/health` и верификации проходят;
  `unified_bench --preset qwen3 --verify-only --mode 0` — exact; `gemm_bench` (e5
  standalone) — verify exact + замеры; `ctx_probe` работает. Инспекция модулей процесса
  `unified_bench` подтверждает загрузку локальной копии
  `engine\build\win\Release\xrt_coreutil.dll`.

### Что подтверждено / закрыто

- Тайл `m=64, n=32, k=64` точен (strict, `max_abs_diff=0`) на всех 12 формах e5-small
  при M=64/256/512, включая `N=384` (12 тайлов, 3 активные колонки); та же геометрия
  (и самое тяжёлое `N=6144`) точна на всех 12 режимах Qwen3-Embedding-0.6B.
- 6-буферный ABI `(opcode, instr, ninst, A, B, C)` и DDR-фолд для C работают на XRT;
  единые PDI с 12 per-mode instruction BO на одном `hw_context` верифицированы exact
  на всех 12 режимах в `ones` и `full` (e5 и Qwen3), переключение режимов стоит ≈0.
- WDDM-лимит 5 `hw_context` и налог ~1.3 мс/launch на смену контекста обойдены единым
  PDI; демон стартует с одним контекстом за ~130 мс (e5) / ~1.7 с (Qwen3, 440 МБ весов).
- `npu-encoder` считает `multilingual-e5-small` (cosine ≥ 0.9988 против fp32-эталона,
  batch==single 1.0, top-1 3/3) и `Qwen3-Embedding-0.6B` (cosine 0.966–0.989 при пороге
  0.95, batch==single 1.0, top-1 4/4, сверка с model card exact); int8-квантизация
  активаций — основной ограничитель точности Qwen3.
- Движок собирается и работает самодостаточно (XRT и `npu_xdna_bridge` вендорены).

## Этап 2.4 — гибридный поиск MCP + NPU (`/search`, sidecar, RRF)

### `POST /search` в `npu-encoder` (AVX2+F16C cosine над mmap fp16)

- **Артефакты:** `engine/src/search.h`, `engine/src/search.cpp`; маршрут подключён в
  `engine/src/main.cpp`; собрано `engine/build/win/Release/npu-encoder.exe` (CMake, Release).
- **Запрос:** `{"sidecar": "<path>", "query_input_ids": [...], "k": 1..256}` (тело ≤ 64 МиБ).
  Демон считает эмбеддинг запроса на NPU тем же `EmbeddingModel` (e5/Qwen3), затем
  `mmap`-ит sidecar (Windows: `FILE_SHARE_READ|WRITE|DELETE`, чтобы MCP мог атомарно
  заменять файл во время поиска), проверяет magic/version/dim/count/размер файла, считает
  dot-произведения AVX2+F16C (scalar-хвост для некратных dim) и возвращает top-k.
  Ответ: `ok, model, dim, count, k, embed_ms, npu_ms, search_ms, total_ms, results:[{id,score}]`.
  Ошибки: 404 (нет sidecar), 400 (битый/усечённый sidecar, несовпадение dim, `k` вне
  1..256, пустой/невалидный `query_input_ids`); валидный пустой sidecar (`count=0`) — 200
  с `results=[]`.
- **Верификация (`engine/tools/verify_search.py`, fastflow Python, numpy-эталон без torch):**
  случайная нормализованная fp32→fp16 матрица (`np.random.default_rng(42)`), одна строка
  выровнена с эмбеддингом запроса; сверка top-k id/порядка и score с numpy fp32 dot по тем же
  fp16-строкам; 3 прогрева + 20 замеров. `client` — Python urllib roundtrip; `total`/`embed`/
  `npu`/`search` — поля ответа демона (`search` = mmap + валидация + AVX2 cosine, `embed`
  включает NPU GEMM + host-часть, `total` — парсинг JSON + embed + поиск, без сериализации
  ответа и HTTP):

| Модель | Векторов × dim | k | order_match | max_score_diff | client med/p90, мс | total med/p90, мс | embed med/p90, мс | npu med/p90, мс | search med/p90, мс |
|---|---|---|---|---|---|---|---|---|---|
| multilingual-e5-small | 2000 × 384 | 10 | true | 4e-7 | 23.823 / 24.633 | 13.770 / 14.030 | 13.257 / 13.487 | 7.671 / 7.797 | 0.487 / 0.536 |
| Qwen3-Embedding-0.6B | 1000 × 1024 | 10 | true | 5e-7 | 89.866 / 92.310 | 80.300 / 81.275 | 79.627 / 80.512 | 38.971 / 39.293 | 0.661 / 0.741 |

  Ошибки для обеих моделей: `missing=404, wrong_dim=400, truncated=400, empty=200,
  k=0:400, q=[]:400` — OK. `max_score_diff` — между C++ AVX2+F16C и numpy fp32 на тех же
  fp16-данных; порядок top-10 совпал полностью. Обе проверки — `PASS`.

### Интеграция в MCP: sidecar, фоновые эмбеддинги, RRF

- **Sidecar `vectors.bin`** лежит рядом с `index.sqlite` (в каталоге workspace-индекса):
  32-байтный заголовок `magic="NPUVEC1\0"`, `version=1` (u32), `dim`, `count`, `flags=0`
  (u32), `reserved=0` (u64), затем `count×dim` fp16 (row-major, L2-нормированные строки),
  отсортированные по chunk id, затем `count` int64 chunk id. Запись — во временный файл +
  `os.replace` (на Windows с retry по `PermissionError`, 20×20 мс), пока демон держит старый
  mmap через `FILE_SHARE_DELETE`; демон открывает sidecar заново на каждый `/search`.
- **Метаданные в SQLite `meta`:** `embed_model`, `embed_dim`, `embed_version`, `embed_count`,
  `embed_updated_at`; при смене модели/размерности/версии формата sidecar и метаданные
  сбрасываются и все чанки переэмбеддятся. Удалённые/заменённые чанки прунятся из sidecar
  при следующем проходе.
- **MCP остаётся stdlib-only:** `EmbeddingService` (поток `npu-rag-embedder`) запускается
  лениво при первом вызове инструмента; `EngineClient` (`http.client`) поднимает демон при
  отсутствии (фиксированный URL по умолчанию `http://127.0.0.1:17653`, cross-process lock
  `engine.lock`, лог `engine.log`); токенизация — через постоянный helper-процесс
  `server/tokenizer_helper.py` (fastflow Python + `tokenizers`, JSON-lines по stdio,
  загружает токенизатор один раз, `Truncation(max_length=512)`).
- **Бэкфилл:** `rag_index`/первый запрос/фоновый скан будят воркер; он батчит чанки
  (`NPU_RAG_EMBED_BATCH_CHUNKS=16`, `EMBED_BATCH_TOKENS=2048`, `EMBED_MAX_TOKENS=512`),
  шлёт `/embed`, после каждой группы атомарно обновляет sidecar+метаданные; при недоступном
  демоне — retry с backoff (`NPU_RAG_EMBED_RETRY_SECONDS=5`), `rag_status` показывает фазу,
  покрытие `vectors X/Y`, модель/dim, `embed_stats` и статус демона.
- **Поиск:** BM25-кандидаты (AND, добор OR до пула, `HYBRID_CAND_MIN=32`,
  `HYBRID_CAND_MAX=100`) + кандидаты `POST /search` (для `path`-фильтра k≥64/4×, до 256,
  фильтрация по SQLite-путям) → RRF `Σ 1/(60+rank)` → сниппеты; при отсутствии векторов
  сразу лексический ответ, при недоступном демоне/смене модели — лексический fallback с
  причиной в заголовке. Горячий путь запроса — один `POST /search` (без отдельного `/health`;
  health/ensure только при connection error/5xx).
- **Сквозная проверка (`engine/tools/verify_mcp_hybrid.py`):** изолированные
  `NPU_RAG_HOME` + fixture-workspace, реальный MCP stdio-процесс, реальный `npu-encoder`
  автостартует на первом вызове `rag_status` (порт 17653); фикстура — 10 коротких
  документов/кода (595 токенов e5 / 436 Qwen3). Для обеих моделей `PASS`: покрытие 10/10,
  sidecar и meta согласованы, семантический запрос «how to stop the server» находит
  `docs/shutdown.md` на 1-м месте (e5 vec 0.837 #1, Qwen3 vec 0.476 #1; BM25-совпадений с
  ним нет), точный идентификатор `warp_drive_flux_capacitor` находит `src/propulsion.py`,
  path-фильтр `docs/` работает, инкрементальный `rag_index` добавляет 11-й чанк и находит
  новый файл. Замеры (медиана / p90, n=5, тёплый демон; `engine_total` — поле `total_ms`
  `/search`, `cosine` — `search_ms`, `tok` — helper):

| Метрика | e5-small | Qwen3-Embedding-0.6B |
|---|---|---|
| Старт MCP (initialize), мс | 136.0 | 92.2 |
| Старт демона (`init_ms`), мс | 121.4 | 1563.5 |
| Бэкфилл 10 чанков: wall / embed / chunks/s | 2162 мс / 0.28 с / 35.29 | 4138 мс / 0.79 с / 12.64 |
| Семантический `rag_search`, MCP roundtrip med / p90, мс | 21.557 / 22.109 | 83.609 / 83.787 |
| `engine_total` med / p90, мс | 10.700 / 10.900 | 72.300 / 72.900 |
| `cosine` med / p90, мс | 0.160 / 0.180 | 0.180 / 0.190 |
| `tokenize_helper` med / p90, мс | 0.100 / 0.200 | 0.100 / 0.100 |
| Лексический запрос `rag_search`, MCP roundtrip med / p90, мс | 23.210 / 23.764 | 84.547 / 85.417 |

  MCP roundtrip включает stdio JSON-RPC, BM25, RRF, SQLite-выборку/сниппеты и `/search`;
  для Qwen3 ~72 мс — эмбеддинг запроса (27 токенов, M=64) на NPU/хосте. Старт MCP < 2 с
  (90–140 мс). Проверка «один демон на машину»: два MCP-процесса с разными workspace и
  разными `NPU_RAG_HOME`, общий URL 17653 → оба отчёта показывают один и тот же `pid`
  демона, оба покрытия 1/1 (PASS).
- **Длинные чанки (реалистичный профиль):** `engine/tools/bench_mcp_long_chunks.py`:
  16 документов × 1 чанк × 512 токенов (итого 8192 токена; путь+символ+контент, обрезка
  `max_pos=512`; `NPU_RAG_EMBED_BATCH_CHUNKS=16`, `BATCH_TOKENS=2048`; те же auto-start MCP):

| Модель | wall, мс | embed, с | chunks/s | tokens/s | последний `/embed` (4 чанка), мс | `init_ms` |
|---|---|---|---|---|---|---|
| e5-small | 10928 | 8.92 | 1.79 | 918.4 | 2220.5 | 121.2 |
| Qwen3-Embedding-0.6B | 30392 | 26.98 | 0.59 | 303.6 | 6766.4 | 1625.8 |

  Здесь доминирует host-часть: e5 attention/LN на 512 токенах, у Qwen3 — causal GQA
  attention O(L²) (см. 403 токена = 981 мс host выше); короткие фикстурные чанки пакуются
  по несколько в один M=512-проход, длинные 512-токенные занимают отдельный M=512-проход.
  Текущий репозиторий (56 файлов, 214 чанков, 495 КБ, медиана 512 токенов у обоих
  токенизаторов) — ориентировочно ~2 мин (e5) / ~6 мин (Qwen3) на первый полный бэкфилл
  при дефолтах (экстраполяция по 16-чанковому замеру; `NPU_RAG_EMBED_MAX_TOKENS` можно
  уменьшить для ускорения ценой усечения контекста). Ускорение host-attention — следующий
  шаг оптимизации, не входящий в этап 2.4 (выполнено в этапе 2.5: 16×512 — 7.1 с /
  3.00 chunks/s, см. ниже).
- **Юнит-тесты:** 33 (было 22): `tests/test_vectors.py` (формат/валидация/roundtrip),
  `tests/test_embeddings.py` (FakeEngine/FakeTokenizer: бэкфилл, sidecar+meta, RRF,
  path-фильтр, смена модели с полным re-embed, прунинг удалённых чанков, лексический
  fallback и восстановление после появления движка, vector-only кандидат), smoke-тест MCP
  запускается с `NPU_RAG_EMBED=0`, чтобы не поднимать реальный демон.

### Что подтверждено / закрыто (этап 2.4)

- `/search` в C++: AVX2+F16C cosine над mmap fp16 sidecar совпадает с numpy fp32-эталоном
  (порядок top-10 exact, расхождение score ≤ 5e-7), корректно обрабатывает ошибки
  (404/400/200-empty), `search`-часть 0.49 мс (e5, 2000×384) / 0.66 мс (Qwen3, 1000×1024);
  sidecar `NPUVEC1` + SQLite meta, атомарная замена с `FILE_SHARE_DELETE`.
- MCP stdlib-only: автостарт демона на первом запросе (один на машину, lock), фоновый
  батчевый бэкфилл, семантика без лексического пересечения, гибрид BM25+vector RRF,
  path-фильтр, инкрементальное обновление, смена модели → re-embed, лексический fallback
  без демона; старт MCP 90–140 мс; 33 теста.
- `rag_status` показывает покрытие/фазу/модель/dim/статистику/движок; `verify_mcp_hybrid.py`
  — PASS для e5-small и Qwen3-Embedding-0.6B; два MCP-процесса переиспользуют один демон.
- Открытый вопрос производительности: длинные 512-токенные чанки на Qwen3 ~0.6 chunks/s
  (host attention O(L²)); вынесено в следующий шаг оптимизации.

### Следующие шаги (закрыты этапом 2.5)

1. Оптимизация host-части Qwen3 (causal GQA attention O(L²): 981 мс на 403 токенах; на
   512-токенных чанках ~1.7 с/чанк) и, при необходимости, сглаживание активаций для точности.
2. Этап 2.5: `Qwen3-Reranker-0.6B` и стадия реранка в `rag_search` (`POST /rerank`,
   топ-20 → топ-8; та же схема PDI/host-части; проверка на парах query-doc).

## Этап 2.5 — `Qwen3-Reranker-0.6B` + оптимизация host-части Qwen3 + реранк в MCP

### Движок: общий декодер и один `hw_context` на embedding + reranker

- **Архитектура:** общий декодер `Qwen3Core` (`engine/src/qwen3.h/.cpp`) используется и
  `Qwen3Embedding`, и `Qwen3Reranker`. Реранкер загружает те же 28 слоёв Qwen3
  (hidden 1024, 16 q-голов / 8 kv-голов, head_dim 128, FFN 3072, vocab 151669) на том же
  unified PDI-кернеле `gemm_i8_q3u_64x64x32.xclbin` (12 режимов, `MODE = vi*4+shape`,
  `M ∈ {64,256,512}`, тайл **64×64×32**, int8 per-channel веса + int8 per-row активации);
  новых артефактов кернела нет. Структурная верификация кернела — прежняя: `unified_bench
  --preset qwen3 --verify-only` (strict `scale_mode=ones` exact на всех 12 режимах + `full`,
  полная матрица `M×K×N` для форм QKV(1024,4096), O(2048,1024), GATEUP(1024,6144),
  DOWN(3072,1024)); ниже — верификация модели на реальных масштабах.
- **Один контекст:** при embedding-модели Qwen3 (`create_qwen3_npu_ctx` +
  `load_with_ctx`) реранкер делит с ней один `hw_context`: `/health` показывает
  `npu_contexts=1`, у embedding `contexts=1, instr_streams=12, weight_bos=112,
  weight_bytes=440401920`, у `reranker` — то же (`modes=12, contexts=1, weight_bos=112,
  max_pos=512, true_token_id=9693, false_token_id=2152`). Оба набора весов (2×440 МБ)
  резидентны; при embedding `e5-small` реранкер поднимает второй контекст
  (`npu_contexts=2`). Тёплый старт: `init_ms` ≈ 415–456 мс на модель.
- **Скоринг:** на последней позиции берутся логиты `yes` (9693) и `no` (2152),
  `logit_diff = yes − no`, `score = sigmoid(logit_diff)`; в ответе `/rerank` есть и
  `scores`, и `logit_diffs`. Цена forward определяется упаковкой: последовательные пары
  жадно пакуются подряд, пока `R = ΣL ≤ 512`, в минимальный M-вариант из `{64,256,512}`
  (без pad-токенов; длинные пары >256 токенов каждая занимают отдельный M=512-проход).
- **Протокол `/rerank`:** `POST /rerank` `{"inputs": [[id,...],...]}` (1..4096 пар,
  1..512 токенов в паре, id в словаре) → `{ok, model, count, total_ms, npu_ms, host_ms,
  scores, logit_diffs}`. Валидация как у `/embed`: пустой `inputs`, пустая пара, >512
  токенов, отрицательный/нецелый id — 400; нет/невалиден реранкер — 400; сбой NPU при
  выполнении — 500. Флаги демона: `--reranker-dir DIR` (явный отсутствующий каталог —
  выход с кодом 1), `--no-reranker`; env `NPU_RAG_RERANKER_DIR`, `NPU_RAG_RERANK=0`;
  без флагов авто-подхват `models/Qwen3-Reranker-0.6B`, если есть.
- **Разделение моделей:** каталог реранкера (sentence-transformers `modules.json` с
  `LogitScore`/`cross_encoder` или `config_sentence_transformers.json` с `CrossEncoder`)
  отвергается как модель эмбеддингов: запуск
  `npu-encoder --model-dir models\Qwen3-Reranker-0.6B --no-reranker` завершается кодом 1 с
  сообщением `model directory is a reranker (CrossEncoder/LogitScore), not an embedding model`.
  В MCP реестры `MODEL_SPECS` и `RERANKER_SPECS` раздельны (`resolve_model_key` не
  принимает `qwen3-reranker-0.6b` и алиасы, `resolve_reranker_key` не принимает
  embedding/e5; покрыто `ModelSeparationTests`).

### Верификация реранкера (`verify_reranker.py`)

- **Условия:** `engine/tools/verify_reranker.py --url http://127.0.0.1:17654 --iters 5`
  против numpy fp32-эталона `qwen3_reranker_reference.py`; **verify=reference,
  scale=real** (int8-веса per-channel + int8-активации per-row на NPU, tiling 64×64×32,
  M-варианты {64,256,512}); шаблон пары — как в MCP (prefix 39 токенов, body ≤ 464,
  suffix 9, `max_pos=512`). Сначала верификация, затем тайминги.
- **Пары query-doc:**

| Пара | Токенов | P(yes) engine | P(yes) fp32 ref | diff engine | diff ref | abs diff |
|---|---|---|---|---|---|---|
| Beijing (релевантная) | 85 | 0.998579 | 0.998952 | 6.5549 | 6.8602 | 0.3053 |
| Gravity (нерелевантная) | 108 | 0.000008 | 0.000007 | −11.6774 | −11.9292 | 0.2518 |
| Paris (нерелевантная) | 129 | 0.007283 | 0.015548 | −4.9149 | −4.1482 | 0.7667 |
| NPU (нерелевантная) | 109 | 0.000268 | 0.000253 | −8.2241 | −8.2799 | 0.0558 |

  `max |Δlogit_diff| = 0.7667` (порог 2.0), корреляция **0.998837** (порог 0.98), порядок
  пар совпал (`[0,2,3,1]` у обоих). Batch из 4 пар одним `/rerank`: `max_eps(batch vs
  single) = 0` (детерминированная упаковка), `total_ms=290.0, npu_ms=216.3, host_ms=73.7`.
- **Ранжирование (5 кандидатов, длины 85/90/88/113/512):** релевантный Beijing получил
  `P=0.998579` (`diff=+6.555`), остальные — `1.8e-5…9.2e-5` (`diff=−9.3…−11.6`, включая
  длинный 512-токенный документ); top-1 совпал с fp32, релевантный выше нерелевантных.
- **Ошибки:** 6/6 → 400 (`empty inputs`, `empty sequence`, `too long` >512, `bad token id`,
  `negative token id`, `non-int token`).
- **Тайминги (медиана / p90, n=5, тёплый демон; `client` — Python HTTP roundtrip,
  `total`/`npu`/`host` — поля ответа):**

| Случай | client med/p90, мс | total med/p90, мс | npu med/p90, мс | host med/p90, мс |
|---|---|---|---|---|
| 1 пара, 85 токенов (M=256) | 154.3 / 156.3 | 140.7 / 141.3 | 113.1 / 113.5 | 27.6 / 27.8 |
| 4 пары, 431 токен (смешанная упаковка) | 298.5 / 301.3 | 286.3 / 287.7 | 214.7 / 215.6 | 71.6 / 72.1 |

  Итог: **PASS** (`max_abs_logit_diff=0.7667`, `corr=0.998837`, `order_match=True`,
  `batch_eps=0`, `top1_agree=True`, `related_beats_unrelated=True`, `errors_ok=True`).

### Бенчмарк `/rerank` по HTTP (`bench_rerank_http.py`)

- Один тёплый демон `Qwen3-Embedding-0.6B + Qwen3-Reranker-0.6B` (общий `hw_context`,
  `npu_contexts=1`, `init_ms` 428.9/431.8 мс). Синтетические последовательности заданной
  длины (id в словаре; содержимое не влияет на стоимость GEMM/host). `--iters 3 --warmup 1`;
  медиана / p90 (nearest-rank) в мс; `packs` — фактическая упаковка (жадная, `R≤512`);
  `client` — HTTP roundtrip, `total`/`npu`/`host` — поля ответа `/rerank`.
  Конфигурация ядра: int8 weights/activations, tiling 64×64×32, M ∈ {64,256,512}.

| Случай | Упаковка | Токенов | client med/p90 | total med/p90 | npu med/p90 | host med/p90 |
|---|---|---|---|---|---|---|
| 1×128 | 1×M256 | 128 | 147.3 / 157.4 | 143.1 / 143.4 | 113.1 / 113.4 | 30.0 / 30.1 |
| 1×256 | 1×M256 | 256 | 162.4 / 175.0 | 158.3 / 160.9 | 113.5 / 113.7 | 44.9 / 47.2 |
| 1×512 | 1×M512 | 512 | 338.0 / 341.1 | 327.2 / 331.1 | 213.9 / 214.1 | 113.3 / 117.1 |
| 4×256 | 2×M512 | 1024 | 605.7 / 613.5 | 598.7 / 601.2 | 426.8 / 427.2 | 171.9 / 174.0 |
| 4×512 | 4×M512 | 2048 | 1307.9 / 1318.2 | 1302.4 / 1302.5 | 853.6 / 855.0 | 447.6 / 448.8 |
| 20×128 | 5×M512 | 2560 | 1452.7 / 1459.1 | 1436.8 / 1444.3 | 1068.5 / 1073.3 | 368.3 / 371.0 |
| 20×256 | 10×M512 | 5120 | 3021.4 / 3049.2 | 3014.0 / 3031.8 | 2142.1 / 2149.0 | 873.5 / 882.8 |
| 20×280 | 20×M512 | 5600 | 5519.7 / 5548.8 | 5511.7 / 5541.0 | 4246.6 / 4256.6 | 1265.8 / 1284.4 |
| 20×384 | 20×M512 | 7680 | 5949.8 / 5958.7 | 5941.0 / 5949.7 | 4261.8 / 4263.3 | 1679.7 / 1686.4 |
| 20×512 | 20×M512 | 10240 | 6543.0 / 6563.5 | 6522.7 / 6541.8 | 4276.1 / 4278.7 | 2246.6 / 2263.1 |

  Стоимость определяется числом M-групп: M=256 ≈ 113 мс NPU, M=512 ≈ 214–216 мс NPU;
  пары ≤256 токенов пакуются по две в M=512 (20×256 → 10 групп ≈ 3.0 с), а пары >256
  токенов (20×280…512) занимают по отдельной M=512-группе (≈ 5.5–6.5 с).

### Токенный бюджет пары (политика по умолчанию)

- `NPU_RAG_RERANK_MAX_TOKENS=512` (**по умолчанию**): полный контекст модели; шаблон
  Qwen3-Reranker — prefix 39 токенов + `<Instruct>: …\n<Query>: …\n<Document>: …` +
  suffix 9 токенов (`<|im_end|>\n<|im_start|>assistant\n think\n\n\n response\n\n`), тело
  усекается токенизатором до `max_tokens − 48 = 464`; инструкция по умолчанию —
  `Given a web search query, retrieve relevant passages that answer the query`. Не режет
  типичные 512-токенные чанки репозитория до ~208 токенов на тело пары.
- `NPU_RAG_RERANK_MAX_TOKENS=256` — быстрый режим: пары укладываются по две в M=512-группу,
  для 20 длинных пар это ~3.0 с вместо ~6.5 с (~2.2× по NPU), ценой усечения тела пары
  (instruct+query+document) до 208 токенов. Шаблон и усечение проверены против `Qwen3RerankerReference` (prefix/suffix
  39/9, body_max 464 при 512; при max_tokens=128 длины `[85,128]` с точными prefix/suffix).

### Оптимизация host-части Qwen3 (эмбеддинг и реранкер)

- **Что сделано:** постоянный глобальный `ThreadPool` (`NPU_RAG_THREADS`, по умолчанию
  `min(hw,16)`) вместо создания потоков на вызов; AVX2-функции `rmsnorm_row_to`,
  `rmsnorm_inplace`, `rmsnorm_quant_row`, `quantize_row`, `dequant_to`,
  `dequant_residual_add`, `swiglu_quant_row`; head-major раскладка Q/K/V
  `[head][kMaxM][D]`; слитый проход dequant QKV + per-head Q/K RMSNorm + RoPE; attention
  блоками по 4 query + `weighted_sum4`; параллельные row-циклы `process_group` через
  `run_rows` (порог `R≥48`). Профилировщик фаз включается `NPU_RAG_PROFILE=1`.
  NPU-часть (int8 GEMM) не менялась; host-часть по-прежнему fp32 на CPU (матмулы модели —
  только на NPU).
- **Верификация эмбеддинга после оптимизации** (`verify_qwen3.py`, те же 12 входов,
  verify=reference, scale=real, tiling 64×64×32, M {64,256,512}): `min cosine = 0.968166`
  (диапазон 0.968166–0.990370, порог 0.95), `min batch consistency = 1.0`, top-1 4/4,
  сверка fp32-эталона с model card — exact; **PASS**.
- **Латентность `/embed` до/после** (`bench_qwen3_http.py --iters 20 --warmup 3`, тёплый
  демон, медиана / p90 в мс; `npu` — сумма `start()+wait()` 112 GEMM, `host = total − npu`):

| Случай | Токенов / упаковка | client med/p90 (до → после) | total med/p90 (до → после) | npu med/p90 (после) | host med/p90 (до → после) |
|---|---|---|---|---|---|
| Одиночный query | 27 → M=64 | 90.95/91.99 → 60.12/69.57 | 76.28/77.38 → 54.88/55.34 | 37.78 / 37.96 | 37.06/37.97 → 17.09/17.48 |
| Одиночный passage | 31 → M=64 | 95.43/96.42 → 61.23/71.12 | 81.41/83.03 → 56.53/57.22 | 37.73 / 37.93 | 42.05/43.48 → 18.77/19.32 |
| Длинный passage | 123 → M=256 | 328.18/330.15 → 153.04/163.22 | 313.53/315.80 → 147.94/148.59 | 113.00 / 113.39 | 194.73/196.47 → 35.04/35.35 |
| Длинный документ | 403 → M=512 | 1219.31/1227.67 → 321.66/329.00 | 1206.08/1213.11 → 315.43/317.71 | 213.29 / 213.80 | 981.18/987.27 → 102.51/103.67 |
| Батч 12 mixed | 402 токена, 1×M=512 | 788.38/791.90 → 305.11/309.65 | 771.33/773.39 → 287.53/291.79 | 213.28 / 215.20 | 547.37/549.21 → 74.40/76.58 |

  Host-часть ускорена в 2.2× (короткий query) — 5.6× (123 токена) — 7.4× (12 mixed) —
  9.6× (403 токена); общий `total` длинного документа 1206 → 315 мс (3.8×), батча
  771 → 288 мс (2.7×). `total` для 403 токенов теперь почти целиком NPU (213 мс) +
  host 102 мс.
- **Длинные чанки MCP после оптимизации** (`bench_mcp_long_chunks.py --model
  qwen3-embedding-0.6b --chunks 16`, те же 16×512 токенов, rerank off, auto-start):
  `mcp_start=84.9 мс`, `init_ms=456.1`, wall **7109 мс**, embed **5.33 с**,
  **3.00 chunks/s**, **1537.0 tokens/s**, последний `/embed` (4 чанка) **1333.7 мс**
  (в этапе 2.4 было 30392 мс / 26.98 с / 0.59 chunks/s / 303.6 tokens/s / 6766.4 мс —
  ускорение ~5× на 512-токенных чанках; e5-small не менялся).

### Интеграция реранка в MCP

- **Токенизация и шаблон (`server/tokenizer_helper.py`):** команда `encode_rerank`
  (отдельный кэш токенизатора реранкера по `model_dir`, кэш prefix/suffix id) собирает
  пару `<prefix><Instruct>: {instruction}\n<Query>: {query}\n<Document>: {doc}<suffix>`,
  режет тело каждой пары до `max_tokens − 48` (по умолчанию 464), возвращает
  `ids/lengths/prefix_tokens/suffix_tokens/body_max_tokens/max_tokens`; пустой список
  документов — пустой `ids` после валидации. `TokenizerClient.encode_rerank` ходит через
  тот же persistent helper-процесс (lock, retry один раз при падении). Сверка с
  `Qwen3RerankerReference`: prefix/suffix 39/9, длины пар и усечение совпали точно.
- **Сервис (`EmbeddingService.rerank`, `EngineClient.rerank`):** быстрый путь — один
  `POST /rerank`; 4xx (нет реранкера/неверная модель) и 5xx/обрыв связи → `ensure()` и
  один retry (демон стартует с `--reranker-dir`, если реранкер включён и каталог есть,
  иначе `--no-reranker`); возвращает `ok/model/count/scores/logit_diffs` и тайминги
  `tokenize_ms`, `client_ms`, `engine_total_ms`, `engine_npu_ms`, `engine_host_ms`.
  `status()` включает `rerank {enabled, model, dir, dir_exists, top, max_tokens}`;
  `rag_status` печатает строку `rerank: …` и `rerank_engine: loaded (modes=12,
  contexts=1, shared_context=True/False, init_ms=…)` либо «не загружен/не запущен».
- **Поиск (`search.py`):** при включённом реранкере пул RRF расширяется до
  `max(k, NPU_RAG_RERANK_TOP=20)`, кандидаты получают `rrf_rank/rrf_score`, затем
  `_rerank_candidates()` шлёт `POST /rerank`, сортирует по конечному score (нефинитные —
  в конец), выставляет `rerank_rank/rerank_score/score`, в сниппетах метки
  `rr #N + rrf #N + bm25 #N + vec score #N`. При отключённом/отсутствующем реранкере,
  ошибке, невалидном числе скоров или исключении — fallback на порядок RRF (или BM25),
  в заголовке `rerank unavailable: <причина>`; path-фильтр сохраняется.
- **Версия/инструкции:** `npu-rag-mcp 0.3.0`, `initialize.instructions` и описания
  инструментов упоминают реранкер; дефолт `NPU_RAG_RERANK=1` (если каталог модели есть).

### Сквозная проверка MCP + реранкер (`verify_mcp_rerank.py`)

- **Условия:** изолированные временные `NPU_RAG_HOME` + fixture-workspace (16 файлов:
  12 docs + 4 code), реальный MCP stdio-процесс (`NPU_RAG_RERANK=1`, модель
  `qwen3-embedding-0.6b`), реальный `npu-encoder` автостартует на 17653 с
  `--reranker-dir models\Qwen3-Reranker-0.6B`; `--iters 5`. Итог: **PASS** (exit 0,
  демон и helper корректно завершены).
- **Старт/статус/бэкфилл:** `mcp_start=85.5 мс` (<2 с); бэкфилл 16/16: wall 2811 мс,
  embed 0.60 с, 26.80 chunks/s, 981 токен, последний батч 597.0 мс. `rag_status`:
  `rerank: enabled · model=Qwen3-Reranker-0.6B · top=20 · max_tokens=512 · dir=… (present)`,
  `rerank_engine: loaded (modes=12, contexts=1, shared_context=True, init_ms=421.5)`,
  движок `init_ms=415.5`, `npu_contexts=1`.
- **Качество выдачи:** 5/5 запросов дали ожидаемый top-1, все с `rr #1 + rrf #1`:
  shutdown → `docs/shutdown.md` (score 0.9999, пул 16→5); solar → `docs/solar.md`
  (0.9952); vector_store → `src/vector_store.py` (1.0000); TLS → `docs/tls.md` (0.9981);
  `warp_drive_flux_capacitor` → `src/propulsion.py` (0.9999). Порядок результатов
  убывает по score; path-фильтр `docs/` — OK; инкрементальный `rag_index` добавил 17-й
  файл, найденный через реранк.
- **Латентность запроса (`k=5/3`, медиана / p90, n=5, тёплый демон, мс):**

| Метрика | semantic+rerank | lexical+rerank (`warp_drive_flux_capacitor`, k=3) | hybrid-only (`NPU_RAG_RERANK=0`) |
|---|---|---|---|
| MCP roundtrip | 1812.242 / 1816.885 | 1670.294 / 1691.374 | 62.816 / 72.424 |
| embed tokenize | 0.2 / 0.2 | 0.2 / 0.2 | 0.1 / 0.2 |
| embed NPU GEMM | 60.5 / 61.0 | 55.5 / 55.8 | 60.7 / 61.1 |
| embed engine total | 60.7 / 61.1 | 55.7 / 56.0 | 60.9 / 61.3 |
| vector cosine | 0.12 / 0.13 | 0.12 / 0.20 | 0.18 / 0.19 |
| rerank tokenize | 0.6 / 0.6 | 0.6 / 0.7 | — |
| rerank engine total | 1729 / 1731 | 1591 / 1611 | — |
| rerank NPU | 1289 / 1291 | 1188 / 1198 | — |
| rerank host | 439 / 442 | 403 / 412 | — |
| BM25 (in-process, 16 чанков, 8 термов) | 0.023 / 0.034 | — | — |

  Первый (холодный) вызов реранка в сессии: `tok 321.8 мс` (загрузка токенизатора
  реранкера в helper), далее 0.6–0.7 мс. Реранк 16 коротких фикстурных пар на ~512-токенном
  бюджете занимает ~1.6–1.7 с (NPU ~1.2–1.3 с + host ~0.4 с); hybrid-only baseline без
  реранка — ~63 мс roundtrip. Разница semantic+rerank и lexical+rerank по rerank engine
  связана с разной упаковкой пар (порядок кандидатов RRF меняет жадную упаковку).
- **Fallback:** при `NPU_RAG_RERANKER_DIR=<...>\missing` демон стартует без реранкера,
  `rag_search` возвращает результаты RRF с заголовком
  `hybrid BM25+vector RRF (AND+OR) · rerank unavailable: reranker model directory not
  found: …\missing · vectors 17/17 …` — OK.
- **Регрессия этапа 2.4:** `verify_mcp_hybrid.py` для `e5-small` и
  `qwen3-embedding-0.6b` с `NPU_RAG_RERANK=0` — оба **PASS** (`rerank: disabled
  (NPU_RAG_RERANK=0)` в `rag_status`), поведение гибридного поиска без реранка сохранено.
- **Юнит-тесты:** 46 (было 33): `tests/test_rerank.py` (шаблон/префиксы/суффиксы/усечение
  против эталона, ошибки helper, `EngineStartCommandTests` для `--reranker-dir`/
  `--no-reranker`, `ModelSeparationTests`), `tests/test_embeddings.py` (+`encode_rerank`/
  `rerank` в fake-клиентах, `RerankServiceTests`, `SearchRerankTests`: сортировка по score,
  fallback на RRF/BM25, ошибки, path-фильтр). `python -m unittest discover -s tests` — OK.

### Что подтверждено / закрыто (этап 2.5)

- Реранкер `Qwen3-Reranker-0.6B` работает на том же unified-кернеле и общем `hw_context`
  с `Qwen3-Embedding-0.6B` (`npu_contexts=1`), точность против fp32: max |Δlogit| 0.77,
  корреляция 0.9988, порядок и top-1 совпадают, batch==single (eps=0), ошибки валидации 400.
- Host-часть Qwen3 оптимизирована: long-doc 403 токена host 981 → 102 мс (total
  1206 → 315 мс), 12 mixed host 547 → 74 мс, 512-токенные чанки Qwen3 ~0.59 → 3.00
  chunks/s; точность эмбеддинга подтверждена (`min cosine 0.968166`).
- MCP: `/rerank` вместо 501, стадия RRF→rerank в `rag_search` (пул 20 → k, сортировка по
  score, метки `rr #N`), fallback на RRF/BM25 с причиной, path-фильтр, инкремент,
  `rag_status` с конфигом и состоянием реранкера, автостарт демона с `--reranker-dir`;
  сквозная проверка `verify_mcp_rerank.py` — PASS, регрессия `verify_mcp_hybrid.py` — PASS.
- Реранкер отделён от моделей эмбеддингов на уровне движка и MCP-конфига; 46 unit-тестов OK.
- Осознанные ограничения: реранк top-20 добавляет ~1.6–1.8 с к запросу (смягчается
  `NPU_RAG_RERANK=0` / `TOP` / `MAX_TOKENS=256`); контекст 512 токенов; host-attention
  всё ещё на CPU (для 20×512 пар ~2.2 с host); точность ограничена int8-активациями.

### Следующие шаги (вне текущего объёма)

1. NPU-кернел attention / более длинный контекст (>512, дополнительные M-варианты или
   чанкинг) — если понадобится качество на длинных документах.
2. Сглаживание активаций (SmoothQuant-подобное) для дальнейшего повышения точности int8 без смены ABI.
3. Батч-реранк по нескольким запросам/кэш скоров, если реранк станет узким местом в
   интерактивном поиске.

## Этап 2.6 — ускорение реранка (кернел v2 + быстрый host)

Числа `/rerank` и MCP в разделе этапа 2.5 — **до** этой оптимизации; ниже — после.
Поведение поиска, шаблон пары, top-20/512 и ABI не менялись. Модель/масштаб:
int8-веса per-channel + int8-активации per-row, тайл **64×64×32**, `MODE = vi*4+shape`,
M-варианты `{64,256,512}`, один PDI / один `hw_context` / 12 instruction streams.

### Кернел v2 (`engine/kernels/gemm_i8_qwen3.py`; с этапа 2.8 — `gemm_i8_unified.py --preset qwen3-embedding-0.6b`)

- **Динамический план воркера (RTP):** вместо статического дерева `if mode==...` на
  каждый из 12 режимов воркер получает через `Buffer(32 int32, use_write_rtp=True)` кортеж
  `[MODE, tile_count, n_blocks, K_div_k, BM]`; barrier дожидается записи, затем выполняет
  одну из двух веток: `BM=1` (M=64) или `BM=4` (M=256/512). В `BM=4` воркер держит 4
  M-тайла A/C одновременно и переиспользует каждый B-токен на 4 M-тайла (в 2 раза меньше
  чтений B и B-DMA на M=256/512); `n_blocks = M_div_m / BM` (1 для M=256, 2 для M=512).
- **Раскладка N-тайлов:** `(col, row, nt) -> col*4*count + nt*4 + row`; у 4 строк колонки
  N-тайлы соседние в B, поэтому B-группа читается одним rank-4 tap (1 BD), а joined C
  дренируется компактным rank-5 tap; `TaskGroup` на блок с `wait=True`.
- **Артефакты:** пересобрано штатно
  `build_kernels.py --preset qwen3-embedding-0.6b --kind unified --force`
  (`NPU_RUNTIME=xrt`, ~1.3 с/режим): `engine/build/kernels/gemm_i8_q3u_64x64x32.xclbin`
  **80 853 Б** (было 298 725 Б) + `m00..m11.bin` (4 288–18 608 Б: m00–m03 4 288,
  m04 8 096, m05 4 768, m06 10 464, m07 4 768, m08 13 872, m09 7 216, m10 18 608,
  m11 7 216). Worker PDI одинаков у всех 12 компиляций (максимум различий метаданных
  **69 Б**). ABI 6 буферов `(opcode, instr, ninst, A, B, C)` сохранён.
- **Верификация до тайминга** (`unified_bench --preset qwen3 --kernels-dir
  engine/build/kernels --verify-only`): все 12 режимов, полная матрица `M×N` против int64
  CPU-эталона, `verify=strict`, `scale_mode=ones` (A=B=1) и `scale_mode=full`
  (A,B ∈ [-127,127]) — **exact, `max_abs_diff=0`** на каждом режиме (65 536–3 145 728
  элементов).
- **Тайминг** (`unified_bench --preset qwen3 --kernels-dir engine/build/kernels --iters 30
  --warmup 3 --seed 42 --no-switch`, один `hw_context`, `create_ms=38.13`; kernel-only =
  `start()+wait()`, e2e = `NpuUnifiedCtx::run` с копиями A/C и BO sync):

| MODE | Слой | Форма (M,K,N) | kernel-only med / p90, мс | e2e med / p90, мс | TOPS (med) |
|---|---|---|---|---|---|
| 0 | QKV | (64, 1024, 4096) | 0.3329 / 0.3454 | 0.3746 / 0.3856 | 1.61 |
| 1 | O | (64, 2048, 1024) | 0.2219 / 0.2328 | 0.2418 / 0.2547 | 1.21 |
| 2 | UP | (64, 1024, 6144) | 0.4327 / 0.4406 | 0.4875 / 0.4967 | 1.86 |
| 3 | DOWN | (64, 3072, 1024) | 0.2704 / 0.2740 | 0.2912 / 0.2971 | 1.49 |
| 4 | QKV | (256, 1024, 4096) | 1.0573 / 1.1259 | 1.2017 / 1.2749 | 2.03 |
| 5 | O | (256, 2048, 1024) | 0.5227 / 0.5275 | 0.5789 / 0.5883 | 2.05 |
| 6 | UP | (256, 1024, 6144) | 1.5003 / 1.6360 | 1.6966 / 1.8307 | 2.15 |
| 7 | DOWN | (256, 3072, 1024) | 0.7172 / 0.7492 | 0.7849 / 0.8175 | 2.25 |
| 8 | QKV | (512, 1024, 4096) | 1.9126 / 2.0267 | 2.1959 / 2.3141 | 2.25 |
| 9 | O | (512, 2048, 1024) | 0.9220 / 0.9364 | 1.0361 / 1.0512 | 2.33 |
| 10 | UP | (512, 1024, 6144) | 2.6746 / 2.7773 | 3.0785 / 3.1769 | 2.41 |
| 11 | DOWN | (512, 3072, 1024) | 1.2993 / 1.3088 | 1.4239 / 1.4406 | 2.48 |

  Сумма медиан 4 форм на слой (kernel-only): **1.2579 мс** (M=64, было 1.3857, −9.2%),
  **3.7975 мс** (M=256, было 4.1530, −8.6%), **6.8085 мс** (M=512, было 7.9142, −14.0%);
  28 слоёв ≈ **35.2 / 106.3 / 190.6 мс** (было 38.8 / 116.3 / 221.6 мс).
- **Отвергнутая гипотеза v3 (`b_col_maj=False` + предупакованный B):** исходная
  раскладка rank-5 B-tap упёрлась в лимит 16 BD на tile (0,0) (`outC_col0` на режиме 4);
  после компактной предупаковки B все 12 режимов собрались и прошли strict exact, но
  сумма M=512 на слой 6.87 мс (хуже 6.85 v2), а M=256 — 4.44 против 3.73 мс. Отброшено,
  финальный кернел — v2 с `b_col_maj=True` и транпозом в загрузке B.

### Host-часть Qwen3: второй раунд

- **Что добавлено в `engine/src/qwen3.cpp`:** AVX2 `exp256_ps` (полином ~1e-7 на
  ограниченном диапазоне) для softmax и стабильного SiLU; полностью векторные max/exp/sum/
  normalize в softmax; векторизованный SwiGLU с одновременным amax по строке и
  `quantize_row_with_amax` (без отдельного прохода поиска максимума); `dot4x2_qk`
  (4 query × 2 key за проход: 6 загрузок на 8 FMA вместо 10 у `dot4_qk`); в SwiGLU/attention
  сохранена устойчивая ветка для отрицательных значений. Существующий глобальный
  `ThreadPool` (`NPU_RAG_THREADS`, по умолчанию `min(hw,16)`) и AVX2-этапы из 2.5
  используются без изменений.
- **Zero-copy C (`engine/src/npu_ctx.{h,cpp}`):** `NpuUnifiedCtx::run_view()` возвращает
  указатель на уже синхронизированный mapped-BO C (`XCL_BO_SYNC_BO_FROM_DEVICE`), без
  копирования C в промежуточный `c_i32`; `run()` оставлен обёрткой для bench/совместимости.
  В `qwen3.cpp` эпилоги читают `cur_c` напрямую. Под `NPU_RAG_PROFILE=1` добавлен профиль
  вызовов (`[npu-prof]`: acopy/async/runobj/startwait/csync; для 20×512 —
  acopy 0.024, async 0.016, runobj 0.005, wait 1.654, csync 0.052 мс на запуск).
- **Профиль фаз 20×512:** `embed=3.8 pre=24.2 deq=142.5 attn=826.2 opost=45.8
  swiglu=121.3 down=36.9` мс; attention остаётся крупнейшей host-фазой (~0.83 с на 20
  последовательностей), но общий host уменьшился с ~2.25 до ~1.49 с.
- **Влияние на точность (verify=reference, scale=real, tiling 64×64×32):**
  - `verify_qwen3.py` — PASS: `min cosine = 0.968829` (диапазон 0.968829–0.990432 при
    пороге 0.95; было 0.968166), batch==single `1.00000000`, top-1 4/4, top-3 совпал
    у всех 4 запросов (`exact_order=1/4` по полному порядку 8 passage), model card exact;
    батч 12: `total=224.59, npu=189.75, host=34.84` мс.
  - `verify_reranker.py` — PASS: `max |Δlogit_diff| = 1.0164` (порог 2.0; было 0.7667),
    корреляция **0.995084** (порог 0.98; было 0.998837), порядок 4 пар совпал
    (`[0,2,3,1]`), `batch_eps=0`, `top1_agree=True`, `relevant_beats_unrelated=True`,
    ошибки 6/6 (400). Небольшой рост Δ из-за переассоциации fp32 в быстрых exp/SiLU перед
    per-row int8-квантованием; ранжирование и top-1 сохранены, пороги пройдены.
    Тайминги (медиана / p90, n=5): 1 пара 85 токенов — `total 117.8/118.0`,
    `npu 101.9/102.2`, `host 15.8/16.0` мс (было 140.7/141.3, 113.1/113.5, 27.6/27.8);
    4 пары 431 токен — `total 231.1/238.0`, `npu 190.0/191.0`, `host 41.1/49.2` мс
    (было 286.3/287.7, 214.7/215.6, 71.6/72.1).

### Бенчмарк `/rerank` по HTTP после ускорения

Условия: один тёплый демон `Qwen3-Embedding-0.6B + Qwen3-Reranker-0.6B` (общий
`hw_context`, `npu_contexts=1`, `init_ms` 1243/1722 мс при холодном старте),
`bench_rerank_http.py --iters 5 --warmup 2`; синтетические последовательности (id в
словаре), `packs` — жадная упаковка `R≤512`; медиана / p90 (nearest-rank), мс.

| Случай | Упаковка | Токенов | client med/p90 | total med/p90 | npu med/p90 | host med/p90 |
|---|---|---|---|---|---|---|
| 1×128 | 1×M256 | 128 | 133.9 / 135.5 | 120.4 / 121.0 | 102.0 / 102.5 | 18.1 / 19.0 |
| 1×256 | 1×M256 | 256 | 135.9 / 145.2 | 131.2 / 131.3 | 102.3 / 102.5 | 29.0 / 29.3 |
| 1×512 | 1×M512 | 512 | 280.8 / 284.8 | 267.4 / 270.4 | 193.2 / 193.4 | 74.1 / 77.2 |
| 4×256 | 2×M512 | 1024 | 509.2 / 510.1 | 494.8 / 495.9 | 384.3 / 384.9 | 110.3 / 111.4 |
| 4×512 | 4×M512 | 2048 | 1086.8 / 1088.7 | 1071.5 / 1073.8 | 765.0 / 769.1 | 306.1 / 311.0 |
| 20×128 | 5×M512 | 2560 | 1195.2 / 1241.3 | 1182.7 / 1225.0 | 960.1 / 973.5 | 222.5 / 251.5 |
| 20×256 | 10×M512 | 5120 | 2473.9 / 2507.2 | 2466.6 / 2488.4 | 1920.0 / 1924.1 | 546.6 / 580.1 |
| 20×280 | 20×M512 | 5600 | 4628.1 / 4636.7 | 4615.4 / 4628.6 | 3843.1 / 3851.8 | 772.1 / 789.4 |
| 20×384 | 20×M512 | 7680 | 4892.2 / 4908.6 | 4883.0 / 4899.2 | 3840.8 / 3846.6 | 1042.2 / 1058.6 |
| 20×512 | 20×M512 | 10240 | 5343.2 / 5365.3 | 5329.8 / 5349.7 | 3838.1 / 3850.3 | 1488.1 / 1511.8 |

Сравнение с этапом 2.5 (медианы, `--iters 3 --warmup 1`; те же формы/тайлинг/ABI):

| Случай | total до → после, мс | npu до → после, мс | host до → после, мс |
|---|---|---|---|
| 1×512 | 327.2 → 267.4 (−18.3%) | 213.9 → 193.2 (−9.7%) | 113.3 → 74.1 (−34.6%) |
| 4×512 | 1302.4 → 1071.5 (−17.7%) | 853.6 → 765.0 (−10.4%) | 447.6 → 306.1 (−31.6%) |
| 20×128 | 1436.8 → 1182.7 (−17.7%) | 1068.5 → 960.1 (−10.1%) | 368.3 → 222.5 (−39.6%) |
| 20×256 | 3014.0 → 2466.6 (−18.2%) | 2142.1 → 1920.0 (−10.4%) | 873.5 → 546.6 (−37.4%) |
| 20×280 | 5511.7 → 4615.4 (−16.3%) | 4246.6 → 3843.1 (−9.5%) | 1265.8 → 772.1 (−39.0%) |
| 20×384 | 5941.0 → 4883.0 (−17.8%) | 4261.8 → 3840.8 (−9.9%) | 1679.7 → 1042.2 (−38.0%) |
| 20×512 | 6522.7 → 5329.8 (−18.3%) | 4276.1 → 3838.1 (−10.2%) | 2246.6 → 1488.1 (−33.8%) |

Итог: 20×512 total −18.3% (6.52 → 5.33 с), NPU −10.2% (4.28 → 3.84 с), host −33.8%
(2.25 → 1.49 с); 20×256 total 3.01 → 2.47 с (быстрый режим `MAX_TOKENS=256` теперь
~2.2× быстрее 512, как и раньше по числу M-групп). Упаковка и стоимость M-групп
сохранились (M=512 ≈ 190 мс NPU, M=256 ≈ 102 мс).

### Регрессия и сквозные проверки после ускорения

- **`verify_mcp_rerank.py --iters 5` — PASS:** 5/5 запросов top-1 с ожидаемым файлом,
  `rr #1 + rrf #1`, path-фильтр, инкремент 16→17, fallback при отсутствии каталога
  реранкера, `rerank_engine: loaded (modes=12, contexts=1, shared_context=True)`,
  `npu_contexts=1`. MCP roundtrip (медиана / p90, мс): semantic+rerank
  **1438.732 / 1439.657** (было 1812.242 / 1816.885, −20.6%), lexical+rerank
  **1332.726 / 1333.495** (было 1670.294 / 1691.374, −20.2%), hybrid-only
  **55.115 / 55.371** (было 62.816 / 72.424). Компоненты реранка (semantic+rerank):
  engine **1369 / 1371** (было 1729 / 1731), npu **1134 / 1137** (было 1289 / 1291),
  host **234 / 236** (было 439 / 442); lexical+rerank: engine 1266/1267, npu 1048/1051,
  host 217/219 (было 1591/1611, 1188/1198, 403/412). Backfill 16/16: wall 2830 мс,
  0.57 с, 28.12 chunks/s.
- **`verify_mcp_hybrid.py` — PASS** для `e5-small` (mcp_start 90.1 мс, backfill 28.40
  chunks/s, semantic roundtrip 11.4 мс) и `qwen3-embedding-0.6b` (mcp_start 89.9 мс,
  backfill 42.68 chunks/s, semantic roundtrip 52.8 мс, engine 41.7 мс).
- **`verify_search.py --vectors 2000 --iters 20` — PASS:** порядок top-10 exact,
  `max_score_diff=5e-7`; поиск 1.167/1.252 мс, embed NPU 35.142/35.431 мс, total
  43.576/44.214 мс.
- **Юнит-тесты:** `python -m unittest discover -s tests` — **46/46 OK**.
- **Стабильность:** серия из 12×20×256 (2.45 с/запрос) и полный прогон
  `bench_rerank_http.py --iters 5 --warmup 2` (включая 20×512 ×7) без сбоев; память
  демона стабильна (~2.64 ГБ). Первый прогон бенчмарка был прерван закрытием консольного
  окна тестового демона (не ошибка движка).

### Что подтверждено / закрыто (этап 2.6)

- Кернел v2 сохраняет ABI, PDI, один `hw_context`, 12 режимов и strict exact на всех 12
  формах (`ones` + `full`, `max_abs_diff=0`); артефакты и instruction streams уменьшены
  (xclbin 298 725 → 80 853 Б), сумма M=512 на слой 7.91 → 6.81 мс (−14%).
- Host-часть Qwen3 ускорена вторым раундом (exp/SiLU/softmax/SwiGLU+amax, `dot4x2_qk`,
  zero-copy C); общий `/rerank` 20×512 6.52 → 5.33 с (−18.3%), MCP roundtrip −20%.
- Качество и поведение поиска сохранены: verify_qwen3 PASS (cos 0.9688), verify_reranker
  PASS (max |Δ| 1.02, corr 0.995), verify_mcp_rerank/verify_mcp_hybrid/verify_search PASS,
  46 тестов; реранкер по-прежнему top-20/512 по умолчанию.

## Этап 2.7 — MCP-ускорение реранка (кэш, ранний выход, bucket 256)

Без пересборки C++/NPU; поведение поиска и ABI движка не менялись. Квалификаторы:
локальный `index.sqlite` рабочего workspace, тёплый демон `Qwen3-Embedding-0.6B +
Qwen3-Reranker-0.6B` (общий `hw_context`), MCP-код запускался отдельным процессом на
`fastflow` Python; `NPU_RAG_RERANK_MAX_TOKENS=512`, `TOP=20`, bucket slack 32.

- **Кэш скоров (`rerank_cache`).** Прямой вызов `EmbeddingService.rerank` на 3 документах:
  первый вызов 651.8 мс (tokenize 383.9 мс холодный helper + engine 253.3 мс, npu 223.8,
  host 29.5), повторный — **0.2 мс** (`cache_ms=0.11`, `cache_hits=3`, `cache_misses=0`,
  scores/logit_diffs совпали). В `do_search` повторный запрос с тем же пулом RRF:
  заголовок `rerank Qwen3-Reranker-0.6B 20→5 [cache 20/20]` (движок не вызывался);
  при изменении файлов/пула видны частичные хиты (`cache 19/20`, `16/20`) — ключ включает
  хэш текста документа, поэтому правка чанка автоматически инвалидирует запись.
- **Bucket-усечение.** Реальный Qwen3-токенизатор (`tokenizer_helper`): для документов
  длиной 257..288 токенов `bucket_trimmed=32`, длины становятся 256 (точный диапазон:
  256 остаётся 256, 257..288 → 256, 289+ без изменений); prefix (39) и suffix (9)
  побайтно совпадают с неусeчённой парой; при длинном query, не помещающемся в тело,
  усечение не применяется.
- **Тесты:** `fastflow\Scripts\python.exe -m unittest discover -s tests` — **54/54 OK**
  (добавлены: кэш hit/miss/инвалидация/лимит/выключатель, ранний выход и fallback,
  bucket-усечение 256/257/288/289/512 и защита query).

### Что подтверждено / закрыто (этап 2.7)

- Кэш скоров, батчевый ранний выход и мягкое усечение 257..288→256 работают в MCP без
  изменения C++/NPU; `rag_status` показывает `rerank_opts` (cache/batch/early_exit/bucket).
- C++-часть предложений (online softmax/4×4 AVX2, double-buffered BO, zero-copy в bo_a)
  и SmoothQuant не входили в эту итерацию: для attention сначала нужно микро-профилирование
  QK/softmax/PV, для BO — замер дробления M=512, для SmoothQuant — калибровка и eval.

## Этап 2.8 — оптимизации по ревью кернелов (унификация, v2 для e5, параллельная сборка)

Реализованы все пять замечаний ревью без изменения ABI (6 буферов
`(opcode, instr, ninst, A, B, C)`), порядка `MODE = vi*4 + shape` и числа потоков
`12` на один PDI / один `hw_context`.

- **Один параметрический кернел.** `gemm_i8_qwen3.py` удалён; `gemm_i8_unified.py`
  содержит `PRESETS` (`e5-small`, `qwen3-embedding-0.6b`), `M_VARIANTS`, `mode_table`
  и `--preset`; `build_kernels.py` импортирует формы/теги/M-варианты из кернела
  (дублирование `M_VARIANTS`/shapes устранено).
- **v2-архитектура для e5-small.** Динамический RTP-план воркера (`BM=1` для M=64,
  `BM=4` для M=256/512) перенесён на e5; неоднородная геометрия e5 (QKV: 3 тайла в
  колонке 0 и 2 в остальных; O/DOWN: колонка 3 неактивна) описана per-column префиксами
  (`counts_by_col`, `prefix_tiles`, `active_cols`), а не жёсткими `col*4*count`.
- **`ctrl_ty` и ожидания DMA.** `ctrl_ty` уменьшен с `(32,)` до `(8,)` int32 (32-байтовое
  выравнивание), мёртвая запись `b[0] = MODE` удалена, воркер читает
  `[n_tiles, n_blocks, K_div_k, BM]`; у `a_hs.fill`/`b_hs.fill` убран избыточный
  `wait=True` (остался только на `c_hs.drain`). Объединение `TaskGroup` на оба
  `n_blocks` для M=512 превышает лимит 16 BD на shim-тайле (`outC_col0`), поэтому
  `TaskGroup` остаётся на один блок.
- **Параллельная сборка.** 12 режимов компилируются через
  `ThreadPoolExecutor(max_workers=6)` с изолированным `cwd` на режим, сбором исключений
  и печатью логов в порядке режимов; проверка идентичности worker PDI (различия только
  в метаданных ≤512 Б) сохранена. Фактическое время сборки: **6.0 с** (qwen3) и
  **5.5 с** (e5) против ~16–24 с последовательно.
- **Артефакты:** оба xclbin теперь **80 853 Б** (worker PDI один и тот же);
  e5: 227 429 → 80 853 Б (2.81× меньше), instruct-потоки 3 148–7 088 Б;
  qwen3: 80 853 Б (без изменений), потоки 3 552–17 520 Б; максимальное различие
  метаданных xclbin — 68 Б (e5) / 70 Б (qwen3).

### Верификация и тайминг после изменений

- **Strict-верификация:** `unified_bench --preset e5 --verify-only` и
  `--preset qwen3 --verify-only` — все 12 режимов × 2 масштаба (`ones`, `full`) =
  24/24 проверок на пресет, **exact, `max_abs_diff=0`**.
- **Тайминг e5-small** (`--iters 30 --warmup 3 --seed 42 --no-switch`,
  `create_ms=9.50`):

| MODE | Слой | Форма (M,K,N) | kernel-only med / p90, мс | e2e med / p90, мс | TOPS (med) |
|---|---|---|---|---|---|
| 0 | QKV | (64, 384, 1152) | 0.1522 / 0.1565 | 0.1681 / 0.1735 | 0.37 |
| 1 | O | (64, 384, 384) | 0.1371 / 0.1445 | 0.1451 / 0.1524 | 0.14 |
| 2 | UP | (64, 384, 1536) | 0.1553 / 0.1603 | 0.1729 / 0.1788 | 0.49 |
| 3 | DOWN | (64, 1536, 384) | 0.1609 / 0.1636 | 0.1719 / 0.1761 | 0.47 |
| 4 | QKV | (256, 384, 1152) | 0.2800 / 0.2902 | 0.3236 / 0.3391 | 0.81 |
| 5 | O | (256, 384, 384) | 0.1775 / 0.1832 | 0.1994 / 0.2046 | 0.43 |
| 6 | UP | (256, 384, 1536) | 0.2818 / 0.2855 | 0.3324 / 0.3423 | 1.07 |
| 7 | DOWN | (256, 1536, 384) | 0.2808 / 0.2967 | 0.3123 / 0.3330 | 1.08 |
| 8 | QKV | (512, 384, 1152) | 0.4258 / 0.4354 | 0.5069 / 0.5227 | 1.06 |
| 9 | O | (512, 384, 384) | 0.2508 / 0.2613 | 0.2840 / 0.2957 | 0.60 |
| 10 | UP | (512, 384, 1536) | 0.4272 / 0.4332 | 0.5310 / 0.5417 | 1.41 |
| 11 | DOWN | (512, 1536, 384) | 0.4608 / 0.4750 | 0.5164 / 0.5324 | 1.31 |

  Сумма медиан kernel-only на слой e5: M=64 0.5934 → 0.6055 мс (+2%, в пределах шума),
  M=256 **1.1226 → 1.0201 мс (−9.1%)**, M=512 **1.7982 → 1.5646 мс (−13.0%)**.
  `verify_e5.py` — PASS (min cosine 0.998797, batch/npu 31.45 мс).
- **Тайминг qwen3** (`create_ms=9.42`): суммы медиан kernel-only на слой M=64
  **1.2675 мс** (было 1.2579), M=256 **3.8261 мс** (было 3.7975), M=512 **6.9738 мс**
  (было 6.8085) — в пределах шума; выигрыш здесь — размер/унификация, а не скорость.
  `verify_qwen3.py` PASS (min cosine 0.968829), `verify_reranker.py` PASS
  (max |Δlogit_diff| 1.0164, corr 0.995084).
- **Сквозные проверки:** `verify_mcp_hybrid.py` PASS для qwen3 (semantic roundtrip
  53.4 мс, backfill 36.46 chunks/s) и e5-small (PASS); `verify_mcp_rerank.py` PASS
  (парсер заголовка обновлён под формат stage 2.7 `8/16→5 (early)`);
  `unittest discover -s tests` — **54/54 OK**.

## Этап 2.9 — асинхронные слоты BO и перекрытие групп (double-buffer pipeline)

- **Async API в `engine/src/npu_ctx.{h,cpp}`.** `NpuUnifiedCtx` теперь держит два
  независимых слота `bo_a/bo_c` (`num_slots()=2`); добавлены `submit_async(slot, ...)`
  (копия A → `TO_DEVICE` → `run.start()` без ожидания) и `wait_async(slot, ...)`
  (ожидание, `FROM_DEVICE`, view на C). `run()`/`run_view()` сохранены как
  синхронная обёртка над слотом 0; ABI кернела/число режимов/PDI не менялись.
  Оценка `npu_ms` при FIFO-ожиданиях исключает ожидание очереди предыдущих запусков.
- **Probe (`engine/tools/async_probe.cpp`, цель `async_probe`).** Подтвердил, что XRT
  допускает два одновременно «висящих» `xrt::run` на одном kernel/hw_context, и проверил
  побайтовое совпадение результатов обоих слотов. QKV `512×1024×4096`, 20 итераций,
  `host-ms=1`: последовательно `wall=58.1 мс` (`npu_sum=36.1`), конвейер
  `wall=35.5 мс` (`npu_sum=34.4`), **speedup 1.63×**, host-работа полностью скрыта.
- **Конвейер в `engine/src/qwen3.cpp`.** `Qwen3Core::process_all()` жадно упаковывает
  независимые M-группы и ведёт до двух `GroupRunner` (состояния слоя/стадии между
  `submit`/`wait`); у каждого слота свой `GroupScratch` (`X/Q/K/V/ctx/a_i8/a_scale`,
  +~16 МБ). Ожидания идут в порядке FIFO-отправки, поэтому NPU группы G+1 перекрывается
  с CPU-эпилогом/attention группы G. Внутри одной группы цепочка GEMM→эпилог остаётся
  последовательной; для одиночной группы поведение синхронное.
- **Бенчмарк `/rerank` (медианы, `bench_rerank_http.py --iters 3 --warmup 1`, тот же
  кернел v2 и тёплый демон):**

| Случай | total до → после, мс | npu до → после, мс | host до → после, мс | ускорение total |
|---|---|---|---|---|
| 1×128 | 133.9 → 132.6 | 102.0 → 100.2 | 18.1 → 18.0 | — |
| 1×512 | 280.8 → 271.7 | 193.2 → 184.7 | 74.1 → 72.7 | — |
| 4×256 (2×M512) | 509.2 → 373.1 | 384.3 → 367.5 | 110.3 → 0.3 | −26.7% |
| 4×512 (4×M512) | 1086.8 → 799.9 | 765.0 → 794.1 | 306.1 → 0.3 | −26.4% |
| 20×128 (5×M512) | 1195.2 → 953.4 | 960.1 → 902.6 | 222.5 → 44.5 | −20.2% |
| 20×256 (10×M512) | 2473.9 → 1851.1 | 1920.0 → 1839.2 | 546.6 → 0.3 | −25.2% |
| 20×280 (20×M512) | 4628.1 → 3505.9 | 3843.1 → 3498.4 | 772.1 → 0.2 | −24.2% |
| 20×384 (20×M512) | 4892.2 → 3658.4 | 3840.8 → 3640.3 | 1042.2 → 0.3 | −25.2% |
| 20×512 (20×512) | 5343.2 → 3976.5 | 3838.1 → 3958.3 | 1488.1 → 0.3 | **−25.6%** |

  В многогрупповом режиме `npu_ms` включает перекрытые CPU-интервалы, поэтому
  `host_ms = total − npu ≈ 0`: запрос упирается в NPU-цепочку, host полностью скрыт
  (для одиночной группы метрики остались раздельными). `20×280` в этом бенчмарке
  идёт без bucket-усечения (синтетические token-id), т.е. 20 групп M=512.
- **Корректность:** `verify_qwen3.py` PASS (min cosine **0.968829**, batch consistency
  1.00000000, top-1 4/4); `verify_reranker.py` PASS (max |Δlogit_diff| **1.0164**,
  corr 0.995084, порядок 4/4, batch_eps=0, top-1 agree; single 115.8 мс, batch 4×431
  токенов 223.8 мс). `unified_bench --preset qwen3 --mode 8` — прежние 1.92 мс kernel.
- **Микро-профиль attention (`attention_head`):** под `NPU_RAG_PROFILE=1` добавлены
  счётчики `attn_qk/attn_soft/attn_pv` (сумма CPU-времени потоков пула). На 20×512:
  `attn≈812–842 мс`, доли **QK 52% / PV 40% / softmax 8%**. Код уже использует
  буфер логитов 4×512 (8 КБ, L1), а не матрицу [L×L] в памяти; QK/PV — O(L²·128)
  FLOPs, близкие к потолку AVX2. Online softmax затрагивает <10% времени attention и
  даёт единичные проценты общего времени (после пайплайна attention и так скрыт под
  NPU), поэтому его переписывание отложено; более перспективен AVX-512/GQA-вариант
  отдельным этапом.

## Этап 2.10 — исправления async-учёта, zero-copy вход, online softmax и AVX2 RoPE

- **`engine/src/npu_ctx.{h,cpp}`:**
  - `submit_async` фиксирует `sl.seq = p.next_seq++` строго после успешного
    `run->start()`; исключение при запуске больше не оставляет пропуск в FIFO-нумерации
    и не ломает `next_wait_seq` в последующих запросах.
  - `xrt::run` создаётся один раз в `create()` (с константным `set_arg(0, 3u)`), в
    `submit_async` меняются только аргументы 1..5 и вызывается `start()`; пересоздание
    выполняется только в catch/ошибочном состоянии (`recreate_run`). На 20×512 это
    убирает ~2240 созданий `xrt::run`.
  - Добавлен `input_ptr(slot)` (writable host-указатель на A BO слота); `qwen3.cpp`
    пишет квантованные активации прямо туда, `s->a_i8` удалён. `submit_async` с
    `A=nullptr` синкает уже подготовленный буфер. В `async_probe` добавлена проверка
    zero-copy и того, что `input_ptr` возвращает `nullptr` для pending/невалидных
    слотов. `[npu-prof] acopy` снизился с `0.033` до `0.000` мс/запуск.
- **`engine/src/qwen3.cpp`:**
  - `attention_head` переписан на online softmax блоками `BK=32`: локальные
    `scores[4][32]` и `o_acc[4][128]`, обновление `m/l/O` на лету и финальная
    нормировка по `l`. Полный массив `[4][L]`, три прохода по нему и `memset` больше
    не нужны; на первом блоке `alpha*O` не загружается/не умножается (O=0).
  - `apply_rope_head` векторизован AVX2 (8 итераций по 8 float вместо 64 скалярных):
    на 4×256 фаза `deq` в профиле снизилась с 27.9 до 26.4 мс.
  - Профилировщики `attn_qk/attn_softmax/attn_pv` перенесены в поля `Qwen3Core`:
    потоки пишут в локальные `AttnProf`, главный поток суммирует после `parallel_for`
    (без гонок). Буфер `row` стал одним общим в `Qwen3Core` вместо двух в `GroupScratch`.
  - Убран избыточный `memset(o_acc)` в `attention_head` (первый блок online-PV
    полностью перезаписывает `o_acc`), финальный блок (yes/no-логиты, L2-норма и
    нормализация embedding) переведён на AVX2/FMA.
- **A/B-бенчмарк 2.9 vs 2.10** (одинаковые условия, чередующиеся запросы, 5 итераций):

| Случай | 2.9 total, мс | 2.10 total, мс | Δ total |
|---|---|---|---|
| 4×256 (2×M512) | 381.8 | 376.2 | −1.5% |
| 20×512 (20×M512) | 4088.3 | 4028.4 | −1.5% |

  На одиночном 1×512 (без профилирования) `host_ms` снизился с 72.7 до 67.6 мс.
  `async_probe`: verify OK, zero-copy OK, pipeline speedup 1.60× на `512×1024×4096`.
- **Корректность:** `verify_qwen3.py` PASS (min cosine **0.968272**, batch consistency
  1.00000000, top-1 4/4); `verify_reranker.py` PASS (max |Δlogit_diff| **1.0477**,
  corr 0.997514, порядок 4/4, batch_eps=0, top-1 agree); `unittest discover -s tests` —
  **54/54 OK**.

## Этап 2.11 — `/search`: top-k heap вместо аллокации всех хитов и чистка мёртвого кода

- `engine/src/search.cpp`: `search_sidecar` больше не копирует все `view.count` хитов
  в `std::vector<Hit> all`; поддерживается min-heap (`std::priority_queue`) размера `k`
  с тем же порядком сравнения (score desc, id asc), после чего `k` элементов
  сортируются. Память — O(k) вместо O(count), лишний проход `nth_element` убран.
- `kMaxK` приведён к документированному диапазону: `256` (ранее `512`).
  В `verify_search.py` добавлена проверка `k=257 → 400`.
- Удалены неиспользуемые `dot128` (`engine/src/qwen3.cpp`) и `read_i64`
  (`engine/src/search.cpp`).
- **Проверка:** `verify_search.py` PASS (`order_match=True`,
  `max_score_diff=0.0000005`, `search` ~1.05 мс на 2000×1024), границы
  `k=256`/`k=257` и tie-ordering проверены отдельно; `unittest` — 54/54 OK.

## Этап 2.12 — AVX2-декодирование BF16 и защита safetensors от переполнения

- `engine/src/qwen3.cpp`: добавлен `bf16_row_to_f32` (`_mm256_cvtepu16_epi32` +
  `_mm256_slli_epi32(..., 16)`), используется при embedding-lookup в
  `GroupRunner::init`, в `read_f32_vec`, при чтении yes/no-строк реранкера и при
  загрузке BF16-весов. Маппинг `st` (`model.safetensors`) остаётся открытым
  намеренно: он нужен для zero-copy чтения таблицы эмбеддингов, страницы
  подкачиваются лениво, а линейные веса после загрузки в NPU освобождаются.
- `engine/src/safetensors.cpp`: при разборе `shape` проверяется переполнение
  произведения размерностей и `elem * elem_size` (`UINT64_MAX`), а также верхняя
  граница размерности `int64_t`; битый заголовок отклоняется до сравнения
  `nbytes` (проверено синтетическим заголовком `[2^32, 2^32]`).
- `verify_qwen3.py` и `verify_reranker.py` — PASS (метрики без изменений),
  `unittest discover -s tests` — 54/54 OK.

## Этап 2.13 — параллельный `/search` на больших sidecar

- `engine/src/search.cpp`: `search_sidecar` распараллеливает скан диапазона
  `0..view.count` при `count >= 4096` (до 8 потоков, по ~2048 векторов на поток;
  главный поток обрабатывает первый чанк). Каждый поток держит локальный top-k
  heap, затем частичные хиты сливаются в общий heap с прежним порядком
  `score desc, id asc`; для `count < 4096` остаётся один поток.
- **Замер (`search_ms`, медиана 5 запросов, k=10, dim=1024):**
  - 10 000 векторов: 4.687 → 2.266 мс (2.07×);
  - 50 000 векторов: 22.005 → 5.609 мс (3.92×).
  Топ-id и score совпали со старым последовательным кодом; отдельно проверен
  tie-ordering через границы чанков (`k=256`).
- `verify_search.py` — PASS (`order_match=True`, `max_score_diff=0.0000005`).

## Этап 2.14 — Python MCP: упаковка реранка, prefetch кэша, сужение пула, throttle sidecar

- `server/npu_rag_mcp/embeddings.py`: перед отправкой misses в `/rerank`
  последовательности сортируются two-pointer порядком («самая длинная + самая
  короткая», пока сумма ≤ 512), чтобы движок упаковывал соседние пары в один
  M=512-проход; `scores`/`logit_diffs` возвращаются в исходный порядок misses.
  Добавлен `rerank_cache_lookup()` — один пакетный запрос в SQLite-кэш без
  обращения к NPU.
- `server/npu_rag_mcp/search.py`: `_rerank_candidates` сначала забирает все
  попадания кэша через `rerank_cache_lookup()`, при уверенном top-1 сразу
  завершает поиск без вызова NPU, а в батчи отправляет только реальные промахи.
  Пул сужается с 20 до `min(pool, max(k, 6))`, когда BM25 #1 совпадает с
  vector #1 и отрыв vector score от #2 ≥ 0.12. Для embedder-заглушек без
  prefetch сохранён прежний путь.
- `server/npu_rag_mcp/embeddings.py`: запись `vectors.bin` при backfill
  выполняется не после каждого батча, а раз в 4 батча или ~2 с, с обязательным
  финальным flush перед `idle`, при stale-чистке и остановке/ошибке.
- **Проверки:** `unittest discover -s tests` — **63/63 OK** (добавлены тесты
  упаковки/восстановления порядка, сужения пула, prefetch+0 NPU, батчей только
  для misses и редкой записи sidecar); `verify_mcp_rerank.py` — PASS (в
  заголовке fixture-запросов пул реранка теперь `6→k`); `verify_mcp_hybrid.py` —
  PASS.

## Этап 2.15 — live-reindex перед поиском и LRU-кэш реранкера 10k

- `server/npu_rag_mcp/indexer.py`: `Indexer.refresh_for_search()` делает
  best-effort `git status --porcelain=v1 -z --untracked-files=all --no-renames`
  с таймаутом 80 мс (env `NPU_RAG_GIT_STATUS_TIMEOUT_MS`), cooldown 0.5 с и
  лимитом 3 синхронных файла. Сравнение с метаданными `files(mtime_ns,size)`
  отсекает неизменившиеся untracked-файлы; изменённые/удалённые 1–3 файла
  обновляются синхронно (BM25 сразу видит свежие строки), больший набор будит
  фоновый воркер. Доступ к store сериализован с фоновым сканом через
  `_scan_lock`; после изменений вызывается `on_change` для фонового backfill
  эмбеддингов. Пути из `git status` дополнительно фильтруются через
  `_rel_allowed()` (SKIP_DIRS и бинарные расширения) ещё до stat/metadata,
  пути-директории с завершающим `/` отбрасываются. Хук добавлен в `do_search`
  перед BM25/vector стадиями; есть `NPU_RAG_LIVE_REINDEX` и
  `NPU_RAG_LIVE_REINDEX_COOLDOWN`/`MAX_FILES`.
- `server/npu_rag_mcp/store.py` + `config.py`: дефолт
  `NPU_RAG_RERANK_CACHE_MAX` снижен с 50000 до **10000**; выделен
  `Store.rerank_cache_prune()`, который вызывается и после вставки в
  `rerank_cache_put_many()`, и по завершении фонового скана индексатора
  (ошибка prune не ломает индексацию). Дефолт лимита синхронизирован в
  `tools/opencode_monitor.pyw` и README.
- **Проверки:** `unittest discover -s tests` — **71/71 OK** (добавлены тесты
  live-refresh modify/delete, парсинга/timeout `git status`, фильтрации
  SKIP_DIRS/бинарников/путей-директорий, пробуждения фонового воркера при
  большом change-set, LRU-prune с bump по попаданию, prune после скана и
  дефолта 10k); реальный smoke на временном git-репозитории
  подтвердил синхронное обновление после правки файла; `verify_mcp_hybrid.py` и
  `verify_mcp_rerank.py` — PASS.

## Этап 2.16 — структурный чанкинг с полной цепочкой символов

- `server/npu_rag_mcp/chunker.py`: `chunk_text()` теперь отслеживает полную
  иерархию символов и сохраняет её в `Chunk.symbol` (до 240 символов):
  - для Python и indentation-языков — по отступам с учётом вложенных
    классов/функций и многострочных сигнатур (глубина скобок); строки,
    docstring/triple-quoted строки и комментарии не ломают цепочку;
  - для C/C++/CUDA/ObjC/Java/C#/JS/TS/Go/Rust/Kotlin/Swift/Scala/Dart/PHP/
    Groovy/Zig — по глубине `{}` с поддержкой Allman-фигурных скобок
    (`class Foo` / `{` на следующей строке), комментариев/строк/символьных
    литералов; квалифицированные имена (`Loader::run`) и Rust lifetimes не
    путаются со строкой;
  - разделитель цепочки — `.` для Python/Java/JS/TS/... и `::` для C/C++/
    Rust/...; для Markdown — иерархия заголовков через ` > `
    (`Title > Section`);
  - локальные `let` в Rust и `const/let/var` вне JS/TS больше не считаются
    определениями символов;
  - разбиение по-прежнему идёт по пустым строкам/границам символов вблизи
    лимита, добавлена граница закрытия блока (`}` / `end`); если у чанка нет
    символа до старта, берётся первый символ внутри.
- Полная цепочка автоматически попадает в FTS-колонку `symbol` (вес BM25 4.0)
  и в `chunk_embed_text()` / `chunk_rerank_text()`, поэтому эмбеддер и реранкер
  видят контекст даже для середины длинной функции.
- Доработки по ревью:
  - `_c_like_symbol` отсекает ложные определения из вызовов/инициализаций
    (`auto x = foo(`, `const auto ptr = std::make_shared<Foo>(`,
    `std::cout << foo(`, `x = bar(`, `obj->run(`): до первой `(` запрещены
    `=`, `.`, `->`, `<<` (имена `operator=`, `operator->`, `operator<<` и др.
    маскируются и распознаются как символы); сдвиги `<<`/`>>` не считаются
    шаблонными скобками;
  - в brace-языках, как и в Python, многострочные вызовы/сигнатуры
    отслеживаются по глубине `(...)` — строки внутри скобок не создают
    ложных символов;
  - в JS/TS `const`/`let`/`var` считаются символами только для
    function/class/arrow-инициализаторов, а не для обычных локальных
    присваиваний и вызовов;
  - `Chunk.symbol` перечисляет до 3 верхнеуровневых символов, начавшихся в
    чанке (плюс цепочка на стартовой строке), через ` | ` в пределах 240
    символов — например `ModelLoader | compute_budget`, чтобы BM25 по полю
    `symbol` находил все короткие функции, попавшие в чанк.
- **Проверки:** `unittest discover -s tests` — **84/84 OK** (добавлены тесты
  длинных методов/вложенных функций, многострочных сигнатур и docstring,
  C++ namespace/Allman-скобок, ложных срабатываний на вызовы/инициализации и
  многострочные вызовы, operator-overloads, JS/TS-инициализаторов,
  Rust `impl`/lifetimes/локальных `let`, вложенных Markdown-заголовков,
  границы закрывающего блока и списка нескольких символов в чанке);
  `verify_mcp_hybrid.py` и `verify_mcp_rerank.py` — PASS.

## Этап 2.17 — кросс-проектный поиск (`extra_workspaces`)

- `server/npu_rag_mcp/mcp.py`: у `rag_search` в `inputSchema` добавлен опциональный
  `extra_workspaces: string[]`; `RAGServer.tool_search()` валидирует тип, разрешает
  относительные пути от текущего workspace, дедуплицирует с учётом регистра (Windows),
  отсекает домашний/корневой каталог (`config.is_refused_workspace_root`), ограничивает
  число чужих workspace (`config.MAX_EXTRA_WORKSPACES = 8`) и открывает только уже
  существующие `config.db_path(root).is_file()` (отсутствующий индекс не создаётся, а
  попадает в `note: skipped ...`). Временные `Store` и query-only `EmbeddingService`
  закрываются в `finally`; для чужих workspace не запускаются tokenizer/фоновый воркер.
- `server/npu_rag_mcp/embeddings.py`: `EmbeddingService.for_workspace()` возвращает
  query-only сервис с общими `client`/`tokenizer`; в query-only режиме из sidecar читается
  только заголовок (`count`), без загрузки всех fp16-строк в память. Добавлен
  `vector_identity()` (модель, dim, версия и число векторов без токенизации/HTTP); при
  несовместимой версии meta/sidecar query-only `count` сбрасывается в 0.
- `server/npu_rag_mcp/search.py`:
  - `WorkspaceSource` + `_do_search_multi()`: BM25 (AND + добор OR) по каждому workspace,
    векторные кандидаты через его sidecar; при недоступности вектора в одном workspace
    остальные продолжают работать, а причина выводится `note:`;
  - preflight-совместимость: перед `emb.search_vectors()` модель/dim и версия sidecar
    чужого workspace сравниваются с основным через `vector_identity()`; при несовпадении
    (`model mismatch` / `sidecar version mismatch`) или `count == 0` лишняя токенизация и
    HTTP `/search` не выполняются, workspace получает `note:` и участвует только в BM25;
  - `rrf_fuse_multi()`: единая RRF-карта с ключами `(source_index, chunk_id)` — локальные
    SQLite id чанков из разных workspace не сталкиваются; ранги считаются внутри каждого
    workspace (BM25 и vector), поэтому выдача не перекошена размером корпуса;
  - один общий пул RRF (≥ k и `NPU_RAG_RERANK_TOP`) уходит в `_rerank_candidates()` один
    раз; к тексту документа добавляется метка workspace, поэтому одинаковые пути из разных
    проектов различаются и в реранке, и в кэше;
  - при гибридном сбое всех векторов — round-robin лексический merge; формат выдачи с
    `extra_workspaces`: заголовок `workspaces=N (label, ...)`, префикс `[label]` у сниппетов,
    `note:` для пропущенных workspace; без `extra_workspaces` вывод не изменился.
- **Проверки:** `unittest discover -s tests` — **94/94 OK** (добавлены
  `tests/test_multi_workspace.py`: namespaced RRF, лексический merge с совпадающими
  локальными id, path-фильтр и notes, общий RRF+один реранк со stub-эмбеддерами,
  частичный отказ вектора, preflight model/version mismatch без вызова `/search`,
  обработка MCP `extra_workspaces` — дубликаты/текущий/нет индекса/нет каталога/лимит/
  валидация; тест query-only `for_workspace` с общим tokenizer, `vector_identity()` и
  отсутствующим sidecar; обновлён smoke-тест схемы и ошибок MCP).

## Этап 2.18 — SmoothQuant-сглаживание активаций Qwen3

- **Мотивация:** основная потеря точности Qwen3 при int8 — выбросы активаций при per-row
  квантизации (веса per-channel почти не теряют). Сглаживание переносит динамический
  диапазон между активациями и весами без изменения ABI кернела, числа/размера weight BO
  (`112` BO / `440 401 920` Б на модель) и времени NPU.
- **Офлайн-калибровка (`engine/tools/calibrate_qwen3.py`, numpy + tokenizers из `fastflow`):**
  собирает детерминированную выборку исходников/доков репозитория (чередуя код и `.md`/`.txt`,
  чанки по 60 строк), для эмбеддинга добавляет query-примеры с инструкцией (сначала, чтобы
  бюджет токенов их не отрезал), для реранкера — пары в официальной prompt-обвязке
  (`prefix 39 + body<=464 + suffix 9`). fp32-эталон считает per-layer `absmax` входов
  четырёх проекций (`qkv`, `o`, `gateup`, `down`), масштабы:
  `s_j = clamp(max|X_j|^α / max|W_j|^(1-α), 1/100, 100)` при `α=0.5` с нормировкой
  геометрического среднего к 1 (глобальный множитель не влияет на результат).
  Команды для полной калибровки:
  - `calibrate_qwen3.py --model-dir models/Qwen3-Embedding-0.6B --max-tokens 4096 --max-len 256 --batch-tokens 512`
    (23 последовательности, 4009 токенов, 9 батчей);
  - `calibrate_qwen3.py --model-dir models/Qwen3-Reranker-0.6B --max-tokens 4096 --max-len 512 --batch-tokens 512`
    (4096 токенов, 8 последовательностей).
- **Формат `smoothquant.bin` (401 440 Б):** magic `NPUSQ1\0\0` (8 Б), little-endian header
  `u32 version=1, layers=28, hidden=1024, q_dim=2048, ffn=3072, resv=0` (32 Б), затем
  layer-major BF16-векторы `qkv[1024], o[2048], gateup[1024], down[3072]` на слой.
  Диапазоны масштабов после калибровки: эмбеддинг `qkv 0.379–5.906`, `o 0.157–4.906`,
  `gateup 0.0095–7.031`, `down 0.149–24.0`; реранкер `qkv 0.371–6.625`, `o 0.266–5.594`,
  `gateup 0.017–6.094`, `down 0.189–25.75`.
- **Движок (`engine/src/qwen3.cpp`):** `Qwen3Core::load_smoothquant()` читает файл опционально
  (нет файла → `smoothquant=false`, прежний режим без изменений), проверяет magic/header
  (совпадение с `config.json`)/точный размер/конечность и положительность масштабов
  (`1e-6 < s <= 1e6`); ошибка — фатальная ошибка загрузки модели с текстом
  `smoothquant.bin: ...`. При загрузке весов колонки умножаются на `s_j` перед per-channel
  int8-квантованием (`quantize_rows(..., col_scale, ...)`); обратные `1/s_j` вшиваются в
  `in_norm_w`/`post_norm_w` для QKV и gate-up, применяются в `attention_head` к `ctx` перед
  O-проекцией и в `swiglu_quant_row` перед down-проекцией (AVX2-умножение). BF16-округление
  масштабов сокращается в произведении `W×s · X/s`, меняя только динамический диапазон
  квантизации. `/health` (эмбеддинг и `reranker`) получил поле `"smoothquant": true|false`;
  строка `"quant"`, `weight_bos=112`, `weight_bytes=440401920`, `modes=12`, `contexts=1`
  не изменились. При выключенном калибровочном файле `/health` показывает
  `"smoothquant": false`.
- **Проверка качества (daemon Qwen3-Embedding + Qwen3-Reranker, `/health` `smoothquant:true`):**
  | Проверка | без `smoothquant.bin` | с `smoothquant.bin` |
  |---|---|---|
  | `verify_qwen3.py` min cosine к fp32 | 0.968272 | **0.991515** (порог 0.95) |
  | batch vs single / top-1 | 1.0 / 4/4 | 1.0 / 4/4 |
  | `verify_reranker.py` max \|Δlogit\| | 1.0477 | **0.8663** (порог 2.0) |
  | `verify_reranker.py` корреляция | 0.997514 | **0.998690** (порог 0.98) |
  | порядок пар / top-1 (реранкер) | match / True | match / True |
  Обе проверки — PASS. На маленьком синтетическом наборе `verify_qwen3.py` `exact_order`
  стал 2/4 против 3/4 (перестановка близких по cosine несвязанных пар); top-1 4/4 сохранён.
- **Латентность (медианы, `bench_qwen3_http.py --iters 10 --warmup 2` и
  `bench_rerank_http.py --iters 5 --warmup 2`):**
  | Сценарий | total без SQ | total с SQ | npu с SQ | host без SQ → с SQ |
  |---|---|---|---|---|
  | embed single query (27 tok) | 40.69 | 40.80 | 34.97 | 5.70 → 5.81 |
  | embed single long (123 tok) | 112.63 | 114.99 | 100.47 | 14.34 → 14.44 |
  | embed long doc (403 tok) | 234.58 | 236.05 | 186.79 | 49.35 → 49.49 |
  | embed batch 12 mixed (402 tok) | 213.75 | 215.52 | 186.30 | 28.84 → 29.34 |
  | rerank 1×512 | 251.8 | 253.4 | 186.5 | 66.5 → 66.7 |
  | rerank 20×512 | 3962.3 | 3968.2 | 3968.0 | 0.2 → 0.2 |
  Отличия в пределах шума NPU-замеров (≈1–2 мс); хост-часть добавляет лишь несколько
  AVX2-умножений (≈0.1–0.5 мс на длинных последовательностях).
- **Проверки:** сборка `cmake --build engine/build/win --config Release --target npu_encoder`
  успешна; `unittest discover -s tests` — **96/96 OK** (добавлен `tests/test_smoothquant.py`:
  формат/порядок BF16-векторов и roundtrip BF16; без numpy тест пропускается).

## Этап 2.19 — Head+Tail усечение реранкера и path-фильтр по workspace-метке

- **Head+Tail для длинных документов (`server/tokenizer_helper.py`):** при превышении бюджета
  пары документ больше не обрезается только по началу (`body_ids[:body_max]`). Если после
  фиксированного префикса `<Instruct>/<Query>/<Document>` остаётся место, документ режется
  на `70%` токенов начала + токены разделителя `\n...\n` + `30%` токенов конца (хвост
  бюджета отдаётся tail, чтобы не терять `return`/обработку ошибок/выводы в конце длинных
  чанков). Правило применяется и к обычному лимиту `body_max` (464 при `max_tokens=512`), и к
  bucket-усечению 257..288→256 (хвост берётся из полного документа, а не из уже обрезанного
  начала). Фиксированные prefix/suffix шаблона сохраняются; при слишком маленьком бюджете
  (`prefix` уже занимает лимит или меньше `len(separator)+2` токенов) остаётся прежняя
  head-only обрезка. Дополнительная токенизация — только при фактической обрезке
  (`encode(body_prefix)` и `encode("\n...\n")`, один раз на запрос).
- **Path-фильтр с меткой workspace (`server/npu_rag_mcp/search.py`, `_do_search_multi`):**
  если `path` начинается с `f"{label}/"` (или равен метке), поиск идёт только по этому
  workspace, а для его BM25 и векторного `/search` префикс метки обрезается до
  относительного пути; `path="other_repo"` означает весь этот workspace. Поддерживаются
  прямые и обратные слэши, регистр метки не важен; без совпадения метки `path` как раньше
  применяется ко всем workspace. В заголовке остаётся исходный `path~"..."` и
  `workspaces=1 (label)`.
- **Тесты:** `unittest discover -s tests` — **100/100 OK** (добавлены проверки head+tail для
  `body_max` и bucket-усечения, сохранения хвостового токена, а также path-фильтра с меткой
  workspace для лексического и гибридного поиска, включая обрезку фильтра для векторов и
  `\`-разделители/голую метку). На реальном `Qwen3-Reranker-0.6B` токенизаторе проверено, что
  длинный документ даёт ровно 512 токенов с сохранёнными `HEAD_MARKER`/`TAIL_MARKER` и
  разделителем `...`.
- **Кэш реранка (`server/npu_rag_mcp/embeddings.py`):** в ключ добавлена версия стратегии
  усечения (`_RERANK_CACHE_FORMAT = "trunc=ht70-v1"`), чтобы старые оценки пар, посчитанные
  head-only усечением, не переиспользовались для длинных документов; кэш прогреется заново
  (LRU-вытеснение).
