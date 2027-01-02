# npu-rag-mcp — план

> Локальный RAG для OpenCode: эмбеддинги и реранкер на AMD Phoenix NPU (XDNA1 / AIE2),
> движок и кернелы — в этом репозитории (`phoenix-mcp`).
>
> **Статус:** этап 1 реализован (MCP работает в OpenCode, лексический BM25; см. `README.md`), этап 2 (NPU-движок и MCP-интеграция, этапы 2.1–2.19) закрыт — гибридный поиск, реранк, кэш, live-reindex, структурный чанкинг, кросс-проектный поиск, SmoothQuant-сглаживание активаций Qwen3 и head+tail усечение длинных документов реранкера, этап 3 (быстрые победы MCP-стороны, 3.1–3.6) закрыт — параметры `rag_search` (`mode`/`min_score`/`glob`/`max_chars`), diversity-кап на файл, `rag_read`, `.npuignore`, `rag_doctor`, `rag_index rebuild` + `rag_cleanup` (153 теста на момент закрытия). Сверх плана реализованы навигационные инструменты `rag_outline`/`rag_related`/`rag_diff`, `rag_stats` с учётом экономии токенов по `mcp_usage.jsonl`, адаптивный flush sidecar при бэкфилле, `rag_read.max_bytes` по умолчанию 1 МБ (лимит на выбранный диапазон, `NPU_RAG_READ_MAX_BYTES`) и доработки монитора (история, алерты, оценка экономии; общая логика в `tools/monitor_core.py`) — **201 тест OK**.
> Этап 2.1 реализован: кернел `engine/kernels/gemm_i8_batched.py` (m=64,n=32,k=64) проверен
> strict-верификацией на всех формах e5-small (M=64/256/512), замеры в `docs/RESULTS.md`.
> Этап 2.2 (базовая часть) реализован: единый PDI-кернел `engine/kernels/gemm_i8_unified.py`
> (12 режимов на одном `hw_context`, strict exact в `ones` и `full`), демон `npu-encoder`
> (`/health`, `/embed`; `multilingual-e5-small`, cosine ≥ 0.9988 к fp32-эталону, PASS).
> Этап 2.3 реализован: `Qwen3-Embedding-0.6B` — единый PDI-кернел `gemm_i8_qwen3.py`
> (12 режимов, тайл 64×64×32, strict exact), авто-детект модели, cosine 0.966–0.989 к
> fp32-эталону (порог 0.95), batch==single, top-1 4/4, PASS. Движок самодостаточен:
> XRT и `npu_xdna_bridge` вендорены в `engine/third_party/` (без `../npu`).
> Этап 2.4 реализован: `/search` в C++ (AVX2+F16C cosine по mmap fp16-sidecar, сверка с
> numpy-эталоном — порядок exact, diff ≤ 5e-7), sidecar `vectors.bin` + SQLite-метаданные,
> MCP stdlib-only: фоновый батчевый бэкфилл через `npu-encoder` (автостарт, один демон на
> машину), гибрид BM25+vector RRF, лексический fallback, `rag_status` с покрытием/движком;
> `verify_mcp_hybrid.py` — PASS для e5-small и Qwen3-Embedding-0.6B, замеры в
> `docs/RESULTS.md`.
> Этап 2.5 реализован: `Qwen3-Reranker-0.6B` на том же unified-кернеле Qwen3, общий
> `Qwen3Core`, один `hw_context` на эмбеддинг+реранкер (`npu_contexts=1`), `POST /rerank`
> (yes/no-логиты последней позиции, шаблон пары на стороне Python, `sigmoid(yes−no)`),
> верификация против fp32: max |Δlogit| 0.77, корреляция 0.9988, порядок/top-1 совпали,
> batch==single — PASS. Host-часть Qwen3 оптимизирована (AVX2 + постоянный ThreadPool:
> long-doc 403 токена host 981→102 мс, 512-токенные чанки 0.59→3.00 chunks/s). В MCP:
> `rag_search` RRF→rerank (топ-20 → k) с fallback на RRF/BM25, `rag_status` с состоянием
> реранкера, автостарт с `--reranker-dir`, реранкер отделён от `MODEL_SPECS`
> (`RERANKER_SPECS`); `verify_reranker.py`, `verify_mcp_rerank.py` и регрессия
> `verify_mcp_hybrid.py` — PASS, 46 тестов. Замеры — в `docs/RESULTS.md`.
> Этап 2.6 реализован: ускорение реранка без изменения качества/поведения — кернел v2
> (`gemm_i8_qwen3.py`: динамический RTP-план воркера `[MODE, tile_count, n_blocks, K_div_k, BM]`,
> BM=1 для M=64 / BM=4 для M=256 и M=512 с переиспользованием B на 4 M-тайла, interleaved
> N-тайлы, тот же 6-буферный ABI / один PDI / 12 режимов / один `hw_context`; strict exact
> `ones`+`full`, `max_abs_diff=0`; xclbin 298 725→80 853 Б, сумма M=512 на слой 7.91→6.81 мс,
> −14%) и второй раунд host-оптимизаций (AVX2 exp/SiLU/softmax/SwiGLU+amax, `dot4x2_qk`,
> zero-copy C). Итог: `/rerank` 20×512 total 6.52→5.33 с (−18.3%, NPU −10.2%, host −33.8%),
> MCP roundtrip с реранком 1.81→1.44 с (−20.6%); `verify_qwen3.py`, `verify_reranker.py`,
> `verify_mcp_rerank.py`, `verify_mcp_hybrid.py`, `verify_search.py` — PASS, 46 тестов.
> Этап 2.7 (MCP-часть) реализован: SQLite-кэш скоров реранкера (`rerank_cache`, ключ =
> модель/инструкция/max_tokens/bucket/query/хэш текста документа, LRU-лимит записей),
> батчевый ранний выход реранка (`NPU_RAG_RERANK_BATCH=8`, пороги уверенности top-1),
> мягкое усечение пар 257..288→256 токенов в `tokenizer_helper` (2 пары в один M=512,
> суффикс и query сохраняются). 54 теста OK.
> Этап 2.8 реализован: единый параметрический `gemm_i8_unified.py --preset` (qwen3-файл
> удалён), v2 (RTP + BM=4) для e5-small с per-column геометрией, `ctrl_ty` 32→8 int32,
> параллельная сборка 12 режимов; strict exact 24/24 на пресет, e5 xclbin 227→81 КБ.
> Этапы 2.9–2.13 реализованы в C++ движке: асинхронные слоты BO и double-buffer pipeline
> (`/rerank` 20×512 −25.6%, host скрыт под NPU), исправления async-учёта, zero-copy вход,
> online softmax, AVX2 RoPE/decoding BF16, защита safetensors от переполнений, `/search`
> с min-heap top-k (`kMaxK=256`) и параллельным сканом sidecar (10k/50k векторов 2.07×/3.92×).
> Этап 2.14 (MCP-часть) реализован: упаковка пар реранка «длинная+короткая», пакетный
> prefetch кэша и ранний выход, сужение пула RRF при согласованном top-1, запись sidecar
> раз в 4 батча/~2 с с финальным flush. 63 теста OK.
> Этап 2.15 (MCP-часть) реализован: live-reindex изменённых/удалённых файлов перед
> `rag_search` (`git status --porcelain`, таймаут 80 мс, cooldown 0.5 с, до 3 синхронных
> файлов, больший change-set — фоновому воркеру), LRU-кэш реранкера 10k. 71 тест OK.
> Этап 2.16 (MCP-часть) реализован: структурный чанкинг с полной иерархией символов
> (`Class.method`, `ns::Class::Method`, Markdown `Title > Section`, до 3 символов через
> ` | `), отсечение ложных символов C/C++/JS/TS/Rust. 84 теста OK.
> Этап 2.17 (MCP-часть) реализован: кросс-проектный поиск `rag_search.extra_workspaces`
> (общий RRF с ключом `(workspace, chunk_id)` и один общий rerank, метки `[workspace]`,
> preflight-проверка model/dim/версии sidecar, `note:` для пропущенных путей). 94 теста OK.
> Этап 2.18 реализован: SmoothQuant-сглаживание активаций Qwen3 — офлайн `calibrate_qwen3.py`
> пишет опциональный BF16 `smoothquant.bin` (401 440 Б), движок при загрузке умножает колонки
> весов на `s_j` и делит активации на `s_j` (RMSNorm QKV/gate-up, `ctx` перед O, SwiGLU перед
> down); ABI/BO/время NPU не меняются, `/health` отдаёт `smoothquant`. verify_qwen3 min cosine
> 0.968→0.992, verify_reranker max |Δlogit| 1.05→0.87 (corr 0.9987). 96 тестов OK.
> Этап 2.19 реализован: head+tail усечение длинных документов реранкера (`tokenizer_helper.py`:
> 70% начала + `\n...\n` + 30% конца для `body_max`/bucket-бюджета) и path-фильтр с префиксом
> workspace-метки в `_do_search_multi` (выбор одного workspace, обрезка префикса для BM25 и
> `/search`). **100 тестов OK**; дальнейшие идеи (AVX-512/attention microkernel, контекст >512,
> NPU-attention, live-reindex для extra-workspaces) — вне текущего объёма.
> Этап 3 (реализован): быстрые победы на MCP-стороне — параметры `rag_search`
> (`mode`/`min_score`/`glob`/`max_chars`), diversity-кап на файл, `rag_read`,
> `.npuignore`, `rag_doctor`, `rag_index rebuild` + `rag_cleanup`; сверх плана —
> `rag_outline`/`rag_related`/`rag_diff`, `rag_stats`, адаптивный flush sidecar,
> `READ_MAX_BYTES` по умолчанию 1 МБ и доработки монитора (детали — в разделе
> «Этап 3» ниже). Дальнейшие идеи (AVX-512/attention microkernel, контекст >512,
> NPU-attention, live-reindex для extra-workspaces, полный MMR, per-workspace
> `npu-rag.json`) — вне текущего объёма.

## Зафиксированные решения

| Вопрос | Решение |
|---|---|
| Каталог проекта | локальный репозиторий `phoenix-mcp` (`<repo>`), пакет/сервер `npu-rag-mcp` |
| Этап 1 | Рабочий MCP сразу: Python 3.13 (`fastflow`), stdlib-only, лексический поиск на SQLite FTS5/BM25 |
| Этап 2 | Свой NPU-движок энкодера в `phoenix-mcp/engine` (движок + кернелы здесь) |
| Что берём из `npu` | Рантайм `npu_xdna_bridge` и XRT-заголовки/библиотека/DLL вендорены в `engine/third_party/` (копия исходников; сборка и запуск без `../npu`); протоколы сборки кернелов и верификации |
| Модели эмбеддингов | Сначала `multilingual-e5-small` (отладка кернела), затем `Qwen3-Embedding-0.6B` (продакшн) |
| Реранкер | `Qwen3-Reranker-0.6B` на том же движке (этап 2.5, реализован): общий `hw_context` с Qwen3-эмбеддингом, `POST /rerank`, стадия RRF→rerank в `rag_search` |
| CPU | Матмулы моделей — только на NPU; на хосте токенизация, attention/нормы (в первом движке), квантизация |
| Векторный поиск | В C++ демоне (`/search`, AVX2-cosine по fp16-матрице); Python MCP остаётся 100% stdlib-only |
| OpenCode | Локальный MCP stdio, `mcp.servers.npu-rag`, `protocol: "legacy"` |
| Diversity выдачи (этап 3) | Кап на файл (`DIVERSITY_MAX_PER_FILE=3`); полный MMR отложен |
| Per-workspace конфиг (этап 3) | Отложен: только `.npuignore`, без `npu-rag.json` |

## Цели и не-цели

**Цели**
- Работающий в OpenCode MCP-сервер с инструментами поиска по коду/докам workspace.
- Семантический поиск (эмбеддинги) и реранк, считаемые на NPU без загрузки CPU тяжёлыми матмулами.
- Воспроизводимые замеры и верификация по протоколу `npu` (см. ниже).

**Не-цели первого объёма**
- Полный отказ от CPU (токенизация, attention, нормы и хранилище остаются на хосте).
- Замена или ускорение LLM-инференса (MoE-модель продолжает жить отдельно, на CPU).
- Облачные/удалённые эмбеддинги, мультипользовательский сервер, GUI.

## Архитектура

```text
OpenCode (на каждый workspace)
   │  MCP stdio (JSON-RPC, legacy)
   ▼
npu-rag-mcp (Python, stdlib)          <- лёгкий, стартует мгновенно
   ├─ chunker / indexer  ──► SQLite (FTS5 BM25 + таблица векторов)
   ├─ search: BM25 + cosine + RRF + rerank-стадия
   └─ HTTP-клиент 127.0.0.1
            │
            ▼
npu-encoder.exe (C++, один общий демон)
   ├─ HTTP: /health, /embed, /rerank, /search
   ├─ XRT-драйвер: engine/src/npu_ctx.cpp — ОДИН hw_context + 12 instr BO
   │  (вендоренный npu_xdna_bridge в engine/third_party — для gemm_bench/ctx_probe; лимит WDDM: 5 контекстов)
   ├─ веса моделей: int8 per-channel в NPU BO (48 BO на e5-small, 112 BO на Qwen3-0.6B)
   ├─ вектора воркспейса: mmap fp16-матрица, AVX2-cosine
   └─ кернел: единый PDI (xclbin) + 12 per-mode instr streams (6-буферный ABI)
```

- MCP-сервер лёгкий и запускается на каждый проект (OpenCode запускает локальный MCP per-directory); другие уже проиндексированные проекты можно подключить к одному `rag_search` через `extra_workspaces` (общий RRF + rerank, временные query-only сервисы без собственного tokenizer/воркера).
- Тяжёлый демон один на машину: MCP поднимает его при первом запросе (lock на фиксированный порт), несколько проектов переиспользуют один процесс и одну загруженную модель.
- Пока демона нет, MCP полностью работоспособен в лексическом режиме.

## Этап 1 — MCP с лексическим поиском (без моделей и NPU)

### Структура

```text
phoenix-mcp/
  PLAN.md
  README.md
  server/npu_rag_mcp/
    __main__.py      # точка входа stdio MCP
    mcp.py           # JSON-RPC: initialize, tools/list, tools/call
    chunker.py       # разбиение файлов на чанки, эвристика символов
    store.py         # SQLite: files, chunks, FTS5, (позже) vectors
    indexer.py       # обход workspace, инкрементальная индексация в фоне
    search.py        # BM25-запросы, нормализация, форматирование выдачи
    config.py        # пути, лимиты, env
  tests/             # unit + smoke MCP over stdio
  docs/RESULTS.md    # замеры этапа 2 (квалификаторы обязательны)
```

### MCP-протокол и инструменты

- Транспорт: stdio, newline-delimited JSON-RPC; логи только в `stderr`.
- Методы: `initialize`, `notifications/initialized`, `ping`, `tools/list`, `tools/call`.
- Сервер стартует мгновенно (< 2 с — требование OpenCode), тяжёлая работа в фоновом потоке.

| Инструмент | Аргументы | Поведение |
|---|---|---|
| `rag_search` | `query: str`, `k: int = 8`, `path: str?`, `extra_workspaces: list[str]?` | Гибридный поиск: BM25 + vector (RRF) → rerank, сниппеты `path:start-end`; с `extra_workspaces` — общий RRF и один rerank по нескольким уже проиндексированным workspace с метками `[workspace]` |
| `rag_index` | `paths: list[str]?`, `force: bool = false` | Запускает фоновую инкрементальную переиндексацию, отвечает сразу |
| `rag_status` | — | Файлы/чанки/прогресс/устаревшие файлы/статус движка (этап 2) |

В `instructions` сервера — короткая подсказка модели, когда вызывать `rag_search`.

### Индексация и чанкинг

- Обход: `git ls-files --cached --others --exclude-standard` при наличии git, иначе обход с игнором `.git`, `node_modules`, `third_party`, `build`, `target`, `dist`, `bin`, `out`, `venv`, `.venv`, `__pycache__`.
- Пропуск бинарников (NUL-байт), файлов больше лимита (по умолчанию 1 МБ), генератов, lock-файлов.
- Чанк: окно ~80 строк, overlap ~15 строк, границы по пустым строкам/символам/закрытию блока; заголовок — полная иерархия символов (`Class.method`, `ns::Class::Method`, Markdown `Title > Section`; до 3 верхнеуровневых символов через ` | ` в пределах 240 символов).
- Для FTS5 индексируется нормализованный текст: split camelCase/snake_case, токены пути/имени файла/символа.
- Инкрементальность: сравнение `mtime_ns` + `size`; изменённые/удалённые файлы переиндексируются в транзакции. Перед `rag_search` — best-effort live-reindex по `git status --porcelain` (1–3 файла синхронно, больший change-set — фоновому воркеру, `NPU_RAG_LIVE_REINDEX=0` отключает).
- Хранилище: `%LOCALAPPDATA%\npu-rag\indexes\<hash workspace>\index.sqlite` + `vectors.bin` (env `NPU_RAG_HOME` для переопределения). Домашний каталог и корень диска как workspace отвергаются; репозиторий не засоряется.

### Поиск (этап 1)

- Санитизация запроса → токены → FTS5 `MATCH` (сначала AND, при малом числе результатов — OR), ранжирование `bm25()` с весами по пути/символу/тексту.
- `path`-фильтр: `LIKE` по пути.
- Выдача: заголовок с путём/строками, сниппет с обрезкой; общий лимит символов, чтобы не жечь контекст.

### Подключение в OpenCode

```jsonc
{
  "$schema": "https://opencode.ai/config.json",
  "mcp": {
    "servers": {
      "npu-rag": {
        "type": "local",
        "command": [
          "<fastflow>\\Scripts\\python.exe",
          "<repo>\\server\\npu_rag_mcp\\__main__.py"
        ],
        "protocol": "legacy"
      }
    }
  }
}
```

- `<fastflow>` — каталог fastflow Python (обычно `$HOME\fastflow`), `<repo>` — каталог репозитория; в JSON обратные слэши удваиваются; параметры (`NPU_RAG_*`) можно передать в `environment` или в окружении.
- Конфиг глобальный `~/.config/opencode/opencode.jsonc` (или проектный), применяется без рестарта.
- `cwd` по умолчанию = workspace проекта, из него вычисляется корень и hash индекса.
- `protocol: "legacy"` — чтобы OpenCode не зондировал `server/discover` (2026-07-28) лишним процессом.
- Проверка: `opencode mcp list` → `connected`, затем реальные вызовы `rag_search`/`rag_index`/`rag_status`.

### Критерии готовности этапа 1

- MCP подключается в OpenCode и отвечает на все три инструмента.
- Unit-тесты: чанкер, нормализация идентификаторов, инкрементальная переиндексация, FTS-поиск.
- Smoke-тест MCP over stdio (initialize → tools/list → tools/call).
- Индекс репозитория `npu` строится за разумное время, `rag_search` находит релевантные места (например, «unified int4 MoE kernel», «weight BO budget»).

## Этап 2 — NPU-движок энкодера

### Кернел: батчевый int8 GEMM

- Операция: `C[M,N] (int32) = A[M,K] (int8) × W[N,K]ᵀ (int8)`, M — «плоские» токены, K/N — размерности слоя.
- **M — это токены батча, а не длина последовательности**: линейные слои энкодера токен-независимы, поэтому
  - одиночный запрос `rag_search`: S = 5–25 токенов → M = S, паддинг до 32/64 (вариант кернела M=32/64);
  - фоновая индексация: B чанков × S токенов → M = B·S = 128–512 (вариант M=128/256);
  - реранк: B пар × S токенов → M до 512+ (тот же батчевый вариант).
  Attention считается отдельно по каждой последовательности на хосте (с маской), на NPU идут только GEMM-ы. M-варианты компилируются заранее (xclbin+insts на каждую форму), хост паддингит M до ближайшего варианта; M кратен 16 (требование AIE2 int8 MMUL).
- Почему не `gemv_ns16`: M=16 даёт переиспользование веса 16× (≈32 оп/байт → ~0.6 TOPS при 20 GB/s) и 105 µs dispatch floor на каждый запуск; для энкодера это тысячи запусков.
- **Стартовый тайл: `m=64, n=32, k=64`** (m — токены, n — выходные каналы, k — глубина):
  - C: 64×32×4 = 8 КБ (аккумулятор держится в L1 на весь K-цикл, C-DMA один раз);
  - A: 64×64 int8 = 4 КБ ×2 (double buffer) = 8 КБ;
  - B: 32×64 int8 = 2 КБ ×2 = 4 КБ;
  - итого ~20 КБ из 64 КБ DM; BD: 2(A) + 2(B) + 1(C) + инструкции — в пределах лимита 16 BD на канал.
  - m=32 — запасной отладочный вариант; m=128/n=64 — только после подтверждённых замеров и проверки бюджета DM/BD (C 128×64×4 = 32 КБ — уже половина SRAM, риск).
- **Выравнивание N**: tile_n выбирается из делимости N/4 (4 колонки) и кратности 16 (int8 MMUL):
  - e5-small: N=384 (Q, K, V в QKV, O, down) → 384/4 = 96 → **tile_n=32** (3 тайла на колонку); QKV fused N=1152 → 1152/4 = 288 → tile_n=32 (9 тайлов); FFN up N=1536 → 1536/4 = 384 → tile_n=32 или 64;
  - Qwen3-Embedding-0.6B: N=1024/4096/6144 → пробовали tile_n=64, но программа воркера
    переполнила память ядра AIE на 432 Б (даже с `-O1`); итоговый **tile_n=32**
    (N/n = 128/32/192/32 — кратно 16 ядрам для всех четырёх форм QKV/O/GATEUP/DOWN).
  Никаких «неровных» делений; паддинг — только там, где иначе нельзя.
- Сборка: `aie.iron` из `fastflow` (xclbin + insts), как в `npu`. При компиляции обязательно `$env:NPU_RUNTIME='xrt'`, иначе aiecc не добавит DDR-офсет `0x80000000` для аргументов с индексом ≥ 5. ABI ядра строго ≤ 6 buffer args: `(opcode, instr, ninst, A, B, C)` — иначе abort прошивки Phoenix. Запуск и замеры — только нативный Windows/XRT (WSL без NPU).
- Верификация по протоколу `npu`:
  1. `--verify` до замеров; structural-тесты (`scale_mode=ones`, strict) — точное совпадение;
  2. реальные масштабы — допуск как в `npu` (bf16-эмуляция fp32), фиксировать `scale_mode` и `max_abs_diff`;
  3. медиана ≥3 независимых запусков + p90;
  4. для каждого числа указывать форму `(M,K,N)` и тайлинг;
  5. отдельно kernel-only и e2e.

### Движок и демон

- `engine/` — C++ (C++17), самодостаточный: `npu_xdna_bridge` и XRT-заголовки/`xrt_coreutil` вендорены в `engine/third_party/{npu_xdna,xrt}` (CMake-пути `NPU_XDNA_ROOT`/`XRT_ROOT`, DLL копируется рядом с `.exe`). Демон `npu-encoder` использует engine-local `npu_ctx` (один `hw_context` на 12 per-mode instruction BO, XRT `xrt_coreutil`), т.к. WDDM даёт только 5 `hw_context` и ~1.3 мс налога за смену контекста; вендоренный `npu_xdna_bridge` остаётся для `gemm_bench`/`ctx_probe` и одиночных замеров.
- Веса: офлайн-конвертер (Python) HF safetensors → per-channel int8 веса + fp16/ fp32 scales + метаданные; загрузка в NPU BO (модели 0.1–0.6 ГБ — с большим запасом к лимиту WDDM).
- Forward: GEMM-ы слоёв на NPU; на хосте — квантизация активаций (per-row int8), bias/scale-эпилог, softmax/attention, LayerNorm/RMSNorm, GELU, residual, pooling.
- HTTP-демон `127.0.0.1`:
  - `GET /health` — модель, устройство, статус загрузки, занятые BO;
  - `POST /embed` — `input_ids` (токенизация и шаблоны на стороне Python) → вектор;
  - `POST /search` — `{sidecar, query_input_ids, k}` (реализовано в 2.4) → демон считает эмбеддинг запроса, маппит `vectors.bin` (`FILE_SHARE_DELETE`), проверяет `NPUVEC1`/dim/размер, считает AVX2+F16C cosine и возвращает top-k `id + score`; замер: 0.49 мс (e5, 2000×384), 0.66 мс (Qwen3, 1000×1024);
  - `POST /rerank` — `{"inputs": [[id,...],...]}` → скоры (`sigmoid(yes−no)` последней позиции, `scores`/`logit_diffs`, `total_ms/npu_ms/host_ms`; реализовано в 2.5, шаблон пары на стороне Python).
- **Векторный индекс**: MCP при индексации пишет sidecar-файл `vectors.bin` рядом с SQLite (fp16-матрица векторов + int64 chunk id + версия/dim, атомарная замена tmp+`os.replace`); метаданные модели/размера/версии — в SQLite `meta` (`embed_*`); демон маппит sidecar на каждый `/search`. Python-клиент остаётся 100% stdlib-only и не импортирует numpy (`tokenizers` — в отдельном helper-процессе на fastflow Python).
- Один экземпляр на машину: cross-process lock `engine.lock` + фиксированный порт (env `NPU_RAG_ENGINE_URL`, по умолчанию `http://127.0.0.1:17653`), автозапуск из MCP при первом запросе инструмента; `rag_status` сообщает pid/модель/init_ms, `engine.log` — лог демона.

### Модели

1. **multilingual-e5-small** (118M, 12 слоёв, hidden 384, FFN 1536, ctx 512, 384d) — первый bring-up:
   - простой BERT-подобный энкодер без RoPE/GQA;
   - матмулочных весов ~22M → 22 МБ int8 (словарь ~96M — lookup, не GEMM): запрос ~1.1 мс стрима весов + 48 запусков × 105 µs ≈ 6–10 мс;
   - 4 GEMM на слой (fused QKV, O, up, down) → 48 запусков на M-вариант;
   - сверка: косинус эмбеддингов и recall@5 против fp32-эталона.
2. **Qwen3-Embedding-0.6B** (28 слоёв, hidden 1024, FFN 3072, GQA 16/8, RoPE, causal, last-token pooling, 1024d) — продакшн (реализован, этап 2.3):
   - свой unified-кернел `gemm_i8_qwen3.py`: формы QKV(1024,4096), O(2048,1024), GATEUP(1024,6144), DOWN(3072,1024), тайл 64×64×32, 12 режимов; с этапа 2.6 — v2 с динамическим RTP-планом воркера и BM=4 для M=256/512 (переиспользование B на 4 M-тайла, компактные rank-4/5 taps);
   - 112 весовых int8 BO (~440 МБ), загрузка/старт ~1.7 с; forward 112 GEMM на запрос (28 слоёв × 4 формы);
   - host-часть: BF16 safetensors → fp32, RMSNorm, per-head Q/K RMSNorm, RoPE theta=1e6, causal GQA attention (AVX2), SwiGLU, last-token pool, L2; инструкция query-эмбеддинга на стороне Python; с этапа 2.6 — быстрые AVX2 exp/softmax/SiLU, fused amax-квантизация, `dot4x2_qk`, zero-copy C (`run_view`);
   - точность: без калибровки cosine 0.968 (основная потеря — per-row int8 активаций, веса почти не теряют); с этапа 2.18 опциональный SmoothQuant (`smoothquant.bin`) поднимает min cosine до 0.992 и снижает reranker max |Δlogit| 1.05→0.87 без изменений ABI/BO/скорости NPU; top-1 retrieval совпадает;
   - CPU-доля: attention при чанке 256 токенов ~15 GFLOP на чанк (для e5-small ~1.2 GFLOP); замеры в `docs/RESULTS.md`.
3. **Qwen3-Reranker-0.6B** — тот же движок (реализован, этап 2.5):
   - скор по yes/no-логитам последней позиции (`yes=9693`, `no=2152`, `sigmoid(yes−no)`), шаблон пары «instruction/query/document» (prefix 39 + body ≤ `max_tokens−48` + suffix 9) на стороне Python;
   - реранк топ-20 кандидатов → топ-8 (`NPU_RAG_RERANK_TOP=20`, `NPU_RAG_RERANK_MAX_TOKENS=512`; 256 — быстрый режим); общий `hw_context` с Qwen3-Embedding-0.6B (`npu_contexts=1`); с 2.7 — кэш скоров в SQLite, батчевый ранний выход и bucket-упаковка 257..288→256;
   - реранкер не выбирается как модель эмбеддингов (`RERANKER_SPECS` отдельно, движок отвергает CrossEncoder-каталог как `--model-dir`); с 2.19 длинные документы при обрезке сохраняют начало и конец (70%/разделитель `\n...\n`/30%), а не только начало.

### Интеграция с MCP (этапы 2.4–2.7, 2.14–2.17 — сделано)

- Векторы хранятся в sidecar `vectors.bin` + метаданные `embed_*` в SQLite `meta`; `rag_index`/скан/первый запрос будят фоновый воркер, который считает эмбеддинги чанков через демон (батчами, с атомарным обновлением sidecar; удалённые чанки прунятся; запись sidecar не чаще раза в 4 батча/~2 с с финальным flush; сверх плана заменено адаптивным flush: ≥16 строк и ~5% новых либо устаревание 60 с).
- При недоступном демоне индекс остаётся лексическим; эмбеддинги досчитываются позже (retry/backoff), `rag_status` показывает покрытие/фазу/статистику/статус движка.
- `rag_search`: BM25-кандидаты (AND+OR пул) + векторные кандидаты (через `POST /search` демона, AVX2-cosine по mmap-матрице, для `path`-фильтра k до 256) → RRF (`k=60`) → `POST /rerank` (пул ≥ `max(k,20)`, сортировка по score) → выдача; при сбое/смене модели — лексический fallback, при отсутствии/ошибке реранкера — порядок RRF с причиной в заголовке.
- Этап 2.14: пары реранка отправляются в порядке «длинная+короткая» для упаковки в M=512; кэш скора читается пакетно до NPU и при уверенном top-1 ранний выход срабатывает без NPU; пул сужается до `min(pool, max(k, 6))` при совпадении BM25#1 и vector#1 с отрывом ≥0.12.
- Этап 2.15: live-reindex изменённых/удалённых файлов перед поиском (`NPU_RAG_LIVE_REINDEX*`), LRU-кэш реранкера `NPU_RAG_RERANK_CACHE_MAX=10000`, prune после вставок и фонового скана.
- Этап 2.17: `rag_search.extra_workspaces` (до `MAX_EXTRA_WORKSPACES=8`) — дополнительные уже проиндексированные workspace открываются только на чтение (query-only `EmbeddingService.for_workspace` с общим tokenizer/клиентом, sidecar читается по заголовку), затем общий RRF с ключами `(source_index, chunk_id)`, один общий `POST /rerank` (в документ добавляется метка workspace), выдача с `[workspace]` и заметками `note:`; preflight сверяет model/dim/версию sidecar, несовместимый workspace идёт только в BM25; live-reindex для чужих workspace не запускается.
- Этап 2.18: SmoothQuant для Qwen3-эмбеддинга и реранкера — офлайн-скрипт `engine/tools/calibrate_qwen3.py` собирает детерминированную выборку кода/доков репозитория (плюс query-примеры для эмбеддинга и prompt-пары для реранкера), считает `s_max(|X_j|)^α / max(|W_j|)^(1-α)` (α=0.5, clamp ±100, нормировка геометрическим средним к 1) и пишет BF16 `smoothquant.bin`; движок читает его опционально при старте, валидирует заголовок/размер/конечность масштабов, вшивает `s` в int8-квантование весов и `1/s` в RMSNorm/SwiGLU/ctx; `/health` сообщает `smoothquant: true|false`.
- Этап 2.19: `rag_search.path` с префиксом метки workspace (`beta_ws/src/...`, в т.ч. `\` и голая метка) выбирает только этот workspace и передаёт в BM25/`/search` обрезанный относительный фильтр; без совпадения метки path применяется ко всем workspace как раньше. В `tokenizer_helper.py` длинные документы реранкера обрезаются head+tail (`70%` начала + `\n...\n` + `30%` конца) под `body_max` (464) или bucket-бюджет (256), сохраняя фиксированный префикс инструкции/запроса и хвост чанка.
- Модель/версия и dim индекса хранятся в метаданных; смена модели/версии → сброс sidecar и re-embed всех чанков.

### Критерии готовности этапа 2

- Кернел проходит верификацию (structural strict + реальные масштабы) и замеры оформлены с квалификаторами.
- Демон отдаёт эмбеддинги e5-small и Qwen3-Embedding-0.6B; косинус/recall@5 не хуже согласованного порога против fp32-эталона.
- MCP-поиск гибридный (BM25 + вектор + RRF), работает при живом и при отсутствующем демоне.
- Реранкер подключён как стадия `rag_search`; замеры латентности: индексация (чанк/с), запрос (embed query, BM25, вектор, реранк).
- Результаты и закрытые гипотезы — в `docs/RESULTS.md` с обязательными квалификаторами (verify-режим, scale mode, форма, тайлинг).

## Этап 3 — быстрые победы (MCP-сторона)

> **Статус:** реализован (3.1–3.6) + дополнительные инструменты и улучшения сверх
> плана (см. ниже). Все пункты — только Python-сторона MCP (stdlib-only), без
> изменений C++-движка, кернелов и ABI. Порядок: 3.1 → 3.6, каждый пункт
> самодостаточен (можно останавливаться после любого).

### 3.1. Параметры `rag_search`

Новые необязательные параметры инструмента (обратная совместимость: по умолчанию
поведение не меняется):

| Параметр | Значения | Поведение |
|---|---|---|
| `mode` | `hybrid` (default) \| `lexical` \| `semantic` | `lexical` — пропустить `embedder.search_vectors` (только BM25); `semantic` — пропустить BM25-кандидаты (в RRF только векторная ветка), реранк без изменений |
| `min_score` | float 0..1 | отсечка финальных результатов по sigmoid-скорам реранкера; если реранк выключен — `note:` и игнор |
| `glob` | fnmatch-шаблон | пост-фильтр путей кандидатов поверх `path`-подстроки (без SQL-изменений) |
| `max_chars` | int | override `SNIPPET_MAX_CHARS` на результат |

Файлы: `mcp.py` (схема `_TOOLS` + парсинг в `tool_search`), `search.py`
(проброс параметров в `do_search`/`_do_search_multi`), `config.py` (лимиты).

### 3.2. Diversity: кап на файл

Проблема: топ выдачи может состоять из нескольких чанков одного файла.
Решение: жадный проход по финальному ранжированию (после реранка / в
lexical-ветке) с капом `DIVERSITY_MAX_PER_FILE = 3` чанков на файл; лишние
не выбрасываются, а отодвигаются за хвост (если k не заполнен — остаются в
выдаче). Полный MMR с попарным cosine по sidecar-векторам отложен — кап
решает основную часть проблемы без новых данных.

Файлы: `search.py`, `config.py`.

### 3.3. `rag_read` — полный текст файла/диапазона

Новый инструмент `rag_read(path, start?, end?, max_bytes?)`: читает файл
**с диска** (источник истины; индекс может устареть), а не из SQLite.
Защита: путь строго внутри workspace (`resolve` + `commonpath`),
бинарь-детект (NUL-байт в первых 8 КБ), лимит `READ_MAX_BYTES` (по умолчанию
1 МБ, `NPU_RAG_READ_MAX_BYTES`, 1 КБ..50 МБ; применяется к выбранному диапазону
строк), `errors="replace"`. Закрывает боль «сниппет обрезан, а нужно тело
функции/файла».

Файлы: `mcp.py` (схема + `tool_read`), `config.py`.

### 3.4. `.npuignore`

Файл в корне workspace, gitignore-синтаксис (комментарии `#`, негация `!`,
`*`/`**` через fnmatch-трансляцию), stdlib-only матчер; загрузка один раз,
инвалидация по mtime. Применение: `indexer._rel_allowed` / `_list_files` /
`refresh_for_search`. `git ls-files` уже уважает `.gitignore` — `.npuignore`
добавляется поверх. Per-workspace конфиг-файл (`npu-rag.json`) отложен.

Файлы: новый `server/npu_rag_mcp/ignore.py`, правки `indexer.py`.

### 3.5. `rag_doctor` — самодиагностика

Новый read-only инструмент: чек-лист `OK/WARN/FAIL` + подсказки «что
починить». Проверяет: конфиг (workspace/index/модель/rerank), `GET /health`
демона, наличие каталогов моделей/кернелов/`tokenizer_helper.py`, python с
`tokenizers`, статистику индекса, покрытие эмбеддингов, sidecar,
`engine.lock`, хвост `engine.log` с ошибками, место на диске.
Переиспользует `embedder.status()` + `engine_client`.

Файлы: новый `server/npu_rag_mcp/doctor.py`, `mcp.py`.

### 3.6. `rebuild` + `rag_cleanup`

- `rag_index` получает параметр `rebuild: bool` — сброс строк
  `files/chunks/fts` + sidecar (`store.reset()`), затем полный force-скан;
  без удаления файла БД и перезапуска сервера.
- `rag_cleanup` — сканирует `%LOCALAPPDATA%\npu-rag\indexes\*` и находит
  индексы, чей workspace больше не существует; `dry_run=true` по умолчанию,
  удаление только с явным `confirm: true`.

Файлы: `store.py` (`reset`), `mcp.py`, `config.py`.

### Сквозные изменения

- `INSTRUCTIONS` в `mcp.py` — упомянуть новые инструменты/параметры.
- Тесты: `test_search_params.py`, `test_diversity.py`, `test_read.py`,
  `test_npuignore.py`, `test_doctor.py`, `test_cleanup.py` + расширение
  `test_mcp_smoke.py`.
- Документация: таблица инструментов и env в `README.md`, статус этапа —
  по образцу 2.x (план → реализация → тесты).

### Критерии готовности этапа 3

- Все новые параметры/инструменты видны в `tools/list`, работают в smoke-тесте
  over stdio; поведение по умолчанию не изменилось (регрессия существующих
  тестов — зелёная).
- `rag_read` не отдаёт файлы вне workspace и бинарники.
- `.npuignore` исключает файлы из индексации и live-reindex.
- `rag_doctor` на живой конфигурации показывает корректный чек-лист.
- `rag_cleanup` в dry-run ничего не удаляет; с `confirm` удаляет только
  осиротевшие индексы.

### Дополнительно (сверх плана)

- **Навигационные инструменты** (только Python MCP, без изменений движка):
  - `rag_outline(path?, glob?, max_files?, max_symbols?)` (`outline.py`) — карта
    символов файла/каталога/glob на том же детекторе, что и чанкер, с диапазонами
    `L{start}-{end}`; пропускает бинарники и файлы > 1 МБ;
  - `rag_related(path, line?, k?, neighbors?, mode?, max_chars?)` (`related.py`) —
    исходный чанк, соседние чанки того же файла и похожие чанки из индекса
    (BM25 + опционально векторы → RRF);
  - `rag_diff(mode?, base?, query?, k?)` (`diff.py`) — git worktree / `git diff`
    от `base`, расхождение диска с индексом (`new`/`modified`/`deleted`) и
    опциональный поиск строк только по изменённым файлам.
- **`rag_stats(all_workspaces?)` + учёт экономии токенов** (`usage.py`,
  `mcp.py`): вызовы MCP пишутся в `NPU_RAG_HOME/mcp_usage.jsonl`; оценка —
  диапазон baseline (top-1 файл на поиск … все уникальные найденные файлы с
  дедупликацией между вызовами), старые записи без списка файлов считаются
  нейтральными (`legacy_records`). Та же оценка используется в мониторе и строке
  `token_savings` в `rag_status` (`usage.aggregate_usage`).
- **Адаптивный flush sidecar при бэкфилле** (`embeddings.py`): запись `vectors.bin`
  не по жёсткому таймеру, а при росте таблицы (≥16 строк и ~5% новых) либо по
  устареванию (60 с; для медленной перезаписи порог растёт до ≤~10% времени
  бэкфилла), плюс обязательный финальный flush перед `idle`/stale-чисткой/стопом.
- **`rag_read.max_bytes`**: значение по умолчанию поднято до 1 МБ
  (`NPU_RAG_READ_MAX_BYTES`, 1 КБ..50 МБ), лимит применяется к выбранному
  диапазону строк, а не ко всему файлу.
- **Монитор** (`tools/opencode_monitor.pyw`, `tools/monitor_core.py`): карточка
  оценки экономии токенов, история снимков (1 ч / 24 ч), алерты в трее, общий
  read-only детектор осиротевших индексов `cleanup.scan_orphans`, сводка
  `rag_doctor` без `RAGServer`; вся non-GUI логика вынесена в `monitor_core.py`.
- **Тесты:** `test_navigation.py`, `test_usage.py`, `test_monitor.py`, расширения
  `test_mcp_smoke.py`/`test_embedding`/`test_cleanup.py`; итого **201 тест OK**.

## Риски и меры

| Риск | Мера |
|---|---|
| CPU-доля attention у Qwen3-0.6B | оптимизировано в 2.5: AVX2 + постоянный ThreadPool (403 токена: host 981→102 мс, total 1206→315 мс; 512-токенные чанки 0.59→3.00 chunks/s); в 2.6 — быстрые AVX2 exp/SiLU/softmax, `dot4x2_qk`, fused amax-квантизация (20×512 host 2.25→1.49 с, attention ~0.83 с); NPU-кернел attention — вне объёма |
| Размер программы/BD кернела Qwen3 при 12 режимах | в 2.6 — единый воркер на все 12 режимов с динамическим RTP-планом `[MODE, tile_count, n_blocks, K_div_k, BM]` (xclbin 299→81 КБ, worker PDI одинаков, diff метаданных ≤69 Б); v3 с предупакованным B собран/проверен, но медленнее v2 (M512 6.87 vs 6.81 мс, M256 4.44 vs 3.80 мс) и отвергнут |
| 105 µs dispatch floor | минимум запусков: fused QKV, fused gate+up, батч по токенам; мерить kernel-only и e2e раздельно; для запроса M=32/64 — паддинг почти бесплатен (веса 22–440 МБ) |
| Переиспользование веса в GEMM | старт m=64/n=32/k=64; double buffering A и B; C в L1 на весь K-цикл; m=128/n=64 — только после замеров |
| Лимит AIE2: 16 BD на канал, 64 КБ DM | стартовый тайл ~20 КБ DM и 5 BD (2A+2B+1C); бюджет DM/BD проверяется до увеличения тайла |
| Нецелое деление N на 4 колонки | tile_n из делимости N/4 и кратности 16: e5-small → 32 (N=384/1152), Qwen3 → 32 (N=1024/4096/6144; n=64 переполнил память программы ядра на 432 Б) |
| Сборка кернелов | `$env:NPU_RUNTIME='xrt'` (DDR-офсет 0x80000000 для аргументов ≥5); ABI ≤ 6 buffer args: (opcode, instr, ninst, A, B, C) |
| WDDM BO-лимит и занятая RAM (LLM 27+ ГБ) | модели RAG 0.1–0.6 ГБ; отдельный процесс; контроль BO в `/health`; при нехватке — int4-веса |
| WDDM лимит `hw_context` (5 на машине) и ~1.3 мс/launch на смену контекста | единый PDI-кернел (12 режимов) + один `hw_context`, per-mode instr BO выбирается на запуске (налог ≈0); 6-буферный ABI без изменений; Qwen3-эмбеддинг и реранкер делят один контекст (`npu_contexts=1`) |
| XRT только Windows, WSL без NPU | сборка кернелов где угодно, запуск/замеры только нативный Windows |
| Демон не запущен/упал | MCP работает в лексическом режиме, автоперезапуск демона, понятный статус в `rag_status` |
| Зависимости Python для токенизаторов (`tokenizers`) | ставятся в `fastflow`; ядро MCP остаётся stdlib-only |

## Порядок работ

1. Этап 1: каркас репозитория, MCP stdio, чанкер/индекс/поиск, тесты, подключение в OpenCode.
2. Этап 2.1: кернел batched int8 GEMM + верификация и бенчмарки.
3. Этап 2.2: движок/демон + e5-small (prepack, forward, сверка с fp32).
4. Этап 2.3: Qwen3-Embedding-0.6B — **сделан** (кернел + движок + верификация/замеры).
5. Этап 2.4: интеграция эмбеддингов в MCP (гибридный поиск) — **сделан** (`/search`, sidecar, RRF, автостарт, `verify_mcp_hybrid.py` PASS для e5 и Qwen3).
6. Этап 2.5: оптимизация host-части Qwen3 (AVX2 + ThreadPool) и `Qwen3-Reranker-0.6B` + реранк-стадия в `rag_search` — **сделан** (`verify_reranker.py`, `verify_mcp_rerank.py` PASS, замеры в `docs/RESULTS.md`; 46 тестов OK).
7. Этап 2.6: ускорение реранка (кернел v2 с динамическим RTP/BM=4 + второй раунд host-оптимизаций) — **сделан** (strict exact `ones`+`full`, `max_abs_diff=0`; `/rerank` 20×512 6.52→5.33 с, MCP roundtrip −20.6%; все verify-скрипты и 46 тестов PASS; замеры в `docs/RESULTS.md`).
8. Этап 2.7: MCP-ускорение реранка без C++/NPU — **сделан** (кэш скоров `rerank_cache`, батчевый ранний выход, bucket-усечение 257..288→256; 54 теста OK; замеры в `docs/RESULTS.md`).
9. Этап 2.8: ревью кернелов — **сделан** (единый параметрический кернел `--preset`, v2 для e5, параллельная сборка; strict exact 24/24).
10. Этапы 2.9–2.13: C++ движок — **сделаны** (async double-buffer BO и pipeline, zero-copy/online softmax/AVX2 RoPE/BF16, safetensors overflow, min-heap `/search`, параллельный скан sidecar).
11. Этапы 2.14–2.15: MCP-оптимизации — **сделаны** (упаковка/prefetch реранка, сужение пула, throttle sidecar; live-reindex перед поиском, LRU-кэш 10k).
12. Этап 2.16: структурный чанкинг — **сделан** (полная цепочка символов, ` | `-списки до 3 символов, отсечение ложных символов).
13. Этап 2.17: кросс-проектный поиск — **сделан** (`rag_search.extra_workspaces`, общий RRF + rerank, preflight model/dim/версии sidecar, метки `[workspace]`; 94 теста OK).
14. Этап 2.18: SmoothQuant для Qwen3 — **сделан** (`calibrate_qwen3.py`, опциональный `smoothquant.bin`, `/health.smoothquant`, без изменений ABI/BO/скорости NPU; verify_qwen3/verify_reranker PASS, 96 тестов OK; замеры в `docs/RESULTS.md`).
15. Этап 2.19: head+tail реранкера и path-фильтр по метке workspace — **сделан** (`tokenizer_helper.py`, `_do_search_multi`; 100 тестов OK).
16. Этап 3: быстрые победы MCP-стороны — **сделан** (3.1 параметры `rag_search` `mode`/`min_score`/`glob`/`max_chars` + fallback semantic→BM25, 3.2 diversity-кап `DIVERSITY_MAX_PER_FILE=3` с переносом излишка в хвост, 3.3 `rag_read` с containment/бинарниками/лимитом по умолчанию 1 МБ (`NPU_RAG_READ_MAX_BYTES`), 3.4 `.npuignore` gitignore-синтаксис с удалением игнорируемых файлов из индекса при live-reindex, 3.5 `rag_doctor` read-only чек-лист OK/WARN/FAIL, 3.6 `rag_index rebuild=true` + `rag_cleanup` dry-run/confirm; 153 теста на момент закрытия).
17. Сверх плана: навигационные `rag_outline`/`rag_related`/`rag_diff`, `rag_stats` + `mcp_usage.jsonl`, адаптивный flush sidecar, `rag_read.max_bytes` 1 МБ на диапазон, монитор (история/алерты/экономия токенов, `monitor_core.py`) — **сделано** (201 тест OK).
