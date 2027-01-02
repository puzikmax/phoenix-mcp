# npu-rag-mcp

Локальный RAG для OpenCode: поиск по коду и документации workspace через MCP.
Целевая конфигурация — эмбеддинги и реранкер на AMD Phoenix NPU (свой движок в `engine/`).

**Текущий статус:**
- **Этап 1 готов** — MCP-сервер работает в OpenCode с лексическим поиском (SQLite FTS5 / BM25).
- **Этап 2.1 готов** — батчевый int8 GEMM-кернел на AIE2 (`m=64,n=32,k=64`) для всех форм
  `multilingual-e5-small` (M=64/256/512) проходит strict-верификацию на NPU
  (полная матрица, `max_abs_diff=0`), замеры — в [docs/RESULTS.md](docs/RESULTS.md).
- **Этап 2.2 (базовая часть) готов** — единый PDI-кернел `gemm_i8_unified.py` (12 режимов
  e5-small на одном `hw_context`, per-mode instr BO; strict `ones` + `full`, exact, смена
  режимов ≈0 мс) и демон `npu-encoder` (`/health`, `/embed`, `/shutdown`): `multilingual-e5-small`
  int8 GEMM на NPU + fp32 хост-часть, сверка с numpy fp32 — cosine ≥ 0.9988, PASS.
- **Этап 2.3 готов** — `Qwen3-Embedding-0.6B` (28 слоёв, hidden 1024, GQA 16/8, RoPE,
  last-token pooling) на том же драйвере: единый PDI-кернел `gemm_i8_unified.py --preset qwen3-embedding-0.6b` (12 режимов,
  тайл 64×64×32, strict exact в `ones`/`full`), авто-детект модели по `config.json`, сверка
  с numpy fp32 — cosine 0.966–0.989 (порог 0.95), batch==single, top-1 4/4, PASS.
- **Этап 2.4 готов** — гибридный поиск в MCP: `POST /search` в C++ (AVX2+F16C cosine по
  mmap fp16-sidecar, сверка с numpy-эталоном — порядок exact, score diff ≤ 5e-7), sidecar
  `vectors.bin` + метаданные в SQLite `meta`, фоновый батчевый бэкфилл через `npu-encoder`
  с автозапуском (один демон на машину, lock/порт), RRF BM25+vector, лексический fallback,
  `rag_status` с покрытием/движком; `verify_mcp_hybrid.py` — PASS для e5-small и
  Qwen3-Embedding-0.6B (замеры — в [docs/RESULTS.md](docs/RESULTS.md)).
- **Этап 2.5 готов** — `Qwen3-Reranker-0.6B` на том же движке: общий декодер `Qwen3Core`,
  один `hw_context` на эмбеддинг+реранкер (Qwen3), `POST /rerank` (yes/no-логиты последней
  позиции, шаблон пары на Python-стороне, `sigmoid(yes−no)`), host-часть Qwen3 оптимизирована
  (AVX2 + постоянный ThreadPool: long-doc host 981→102 мс, batch 12 mixed 547→74 мс);
  в MCP `rag_search` появилась rerank-стадия (RRF top-20 → top-k, fallback на RRF/BM25,
  path-фильтр), `verify_reranker.py` и `verify_mcp_rerank.py` — PASS, 46 unit/smoke-тестов.
- **Этап 2.6 готов** — ускорение реранка без изменения качества/поведения: кернел v2
  (динамический RTP-план воркера, BM=1/4 с переиспользованием B на 4 M-тайла, interleaved
  N-тайлы, те же 6-буферный ABI / один PDI / 12 режимов / один `hw_context`; strict exact
  `ones`+`full`, `max_abs_diff=0`) и второй раунд host-оптимизаций (векторные exp/SiLU/
  softmax/SwiGLU+amax, `dot4x2_qk`, zero-copy C). `/rerank` 20×512: **6.52 → 5.33 с
  (−18.3%)**, MCP roundtrip с реранком **1.81 → 1.44 с (−20.6%)**; xclbin 299 → 81 КБ;
  `verify_qwen3.py`, `verify_reranker.py`, `verify_mcp_rerank.py`, `verify_mcp_hybrid.py`,
  `verify_search.py` — PASS, 46 тестов.
- **Этап 2.7 (MCP-часть) готов** — ускорение rerank-стадии без пересборки C++: SQLite-кэш
  скоров `logit_diff` по ключу `(model, instruction, max_tokens, bucket, query, doc_hash)`
  (повторные пары не уходят в движок), батчевый ранний выход реранка при уверенном top-1
  (`NPU_RAG_RERANK_BATCH`, `NPU_RAG_RERANK_EARLY_*`), мягкое усечение пар 257..288→256
  токенов для упаковки двух пар в один M=512 (`NPU_RAG_RERANK_BUCKET*`); 54 теста OK.
- **Этап 2.8 готов** — ревью кернелов: единый параметрический `gemm_i8_unified.py --preset`
  (qwen3-файл удалён), v2 (RTP + BM=4) для e5-small с per-column геометрией, `ctrl_ty`
  32→8 int32, без лишних `wait=True`, параллельная сборка 12 режимов (6 потоков, ~5.5–6 с);
  strict exact 24/24 на пресет, e5 xclbin 227→81 КБ, M=512 слой −13%.
- **Этап 2.9 готов** — асинхронные слоты BO (2 слота) и double-buffer pipeline в Qwen3:
  NPU-группа перекрывается с CPU-эпилогом/attention; `/rerank` 20×512 5.33→3.98 с
  (−25.6%), host-часть скрыта под NPU.
- **Этап 2.10 готов** — исправления async-учёта (`seq` только после `run.start()`,
  переиспользование `xrt::run`), zero-copy буфер активаций, online softmax в attention,
  AVX2 RoPE; `verify_qwen3.py`/`verify_reranker.py` — PASS.
- **Этап 2.11 готов** — `/search`: min-heap top-k O(k) вместо копии всех хитов, `kMaxK=256`,
  чистка мёртвого кода.
- **Этап 2.12 готов** — AVX2-декодирование BF16, защита парсера safetensors от переполнения
  размерностей.
- **Этап 2.13 готов** — параллельный `/search` на больших sidecar (≥4096 векторов, до 8
  потоков): 10k векторов 4.69→2.27 мс, 50k 22.0→5.61 мс.
- **Этап 2.14 (MCP-часть) готов** — упаковка пар реранка «длинная+короткая», пакетный
  prefetch кэша и ранний выход при уверенном top-1, сужение пула RRF, адаптивный flush
  sidecar: по мере роста таблицы (≥16 строк и ~5% новых) либо по устареванию (60 с; для
  медленной перезаписи порог растёт до ≤~10% времени бэкфилла) + финальный flush.
- **Этап 2.15 (MCP-часть) готов** — live-reindex изменённых/удалённых файлов перед
  `rag_search` по `git status --porcelain` (таймаут 80 мс, cooldown 0.5 с, до 3 синхронных
  файлов, больший change-set — фоновому воркеру), LRU-кэш реранкера 10k.
- **Этап 2.16 (MCP-часть) готов** — структурный чанкинг с полной иерархией символов
  (`Class.method`, `ns::Class::Method`, Markdown `Title > Section`, до 3 символов через
  ` | `), отсечение ложных символов в C/C++/JS/TS/Rust.
- **Этап 2.17 (MCP-часть) готов** — кросс-проектный поиск: `rag_search` принимает
  `extra_workspaces` (пути уже проиндексированных репозиториев) и ищет сразу по нескольким
  workspace с общим RRF и одним общим реранком; результаты помечаются `[workspace]`,
  несовместимые model/dim/версия sidecar отсекаются preflight-проверкой (workspace остаётся
  в BM25 с `note:`), невалидные/непроиндексированные/дублирующие пути пропускаются с
  `note:`; 94 теста OK.
- **Этап 2.18 готов** — SmoothQuant-сглаживание активаций Qwen3: офлайн-калибровка
  `calibrate_qwen3.py` пишет компактный BF16 `smoothquant.bin` (401 440 Б на модель), движок
  опционально подхватывает его при старте (веса `W×s`, активации `×1/s` в RMSNorm/SwiGLU/
  attention-output); ABI кернела, число/размер weight BO и время NPU не меняются,
  `/health` показывает `smoothquant`. `verify_qwen3.py` PASS (min cosine 0.968→0.992),
  `verify_reranker.py` PASS (max |Δlogit| 1.05→0.87, corr 0.9987); 96 тестов OK.
- **Этап 2.19 готов** — качество реранка длинных чанков и path-фильтр в кросс-проектном
  поиске: документы реранкера при обрезке до `body_max`/bucket-бюджета сохраняют начало и
  конец (`70%` + `\n...\n` + `30%`) вместо отбрасывания всего хвоста; `rag_search.path`
  понимает префикс workspace-метки (`path="other_repo/src/..."` ищет только в этом
  workspace и обрезает префикс для БД/векторов); 100 тестов OK.
- **Самодостаточность:** движок собирается и работает без соседнего репозитория `../npu`
  (XRT-заголовки/библиотека/DLL и рантайм `npu_xdna_bridge` вендорены в `engine/third_party/`).
- Все подэтапы 2.1–2.19 закрыты; дальнейшие идеи (C++-оптимизация attention/AVX-512,
  длинный контекст >512, NPU-attention, live-reindex для чужих workspace) — вне текущего
  объёма (см. [PLAN.md](PLAN.md)).
- **Этап 3 готов** — быстрые победы на MCP-стороне (только Python, stdlib; C++/кернелы/ABI не
  менялись): у `rag_search` появились параметры `mode` (`hybrid`/`lexical`/`semantic`),
  `min_score` (отсечка по rerank-score), `glob` (fnmatch-фильтр путей) и `max_chars`
  (размер сниппета); diversity-кап `DIVERSITY_MAX_PER_FILE=3` (не более 3 чанков на файл в
  начале выдачи, излишек переносится в хвост, ничего не отбрасывается); новый инструмент
  `rag_read` (полный текст файла или диапазон строк, отказ вне workspace и для бинарников);
  `.npuignore` (gitignore-синтаксис) исключает файлы из индексации и live-reindex;
  `rag_doctor` — read-only чек-лист OK/WARN/FAIL (конфиг, индекс, модель/каталоги, демон
  `/health`, tokenizer helper, покрытие эмбеддингов, sidecar, `engine.log`, место на диске);
  `rag_index rebuild=true` сбрасывает строки индекса и sidecar и переиндексирует всё заново;
  `rag_cleanup` удаляет осиротевшие индексы workspace (по умолчанию dry-run, `confirm=true` —
  удаление); навигационные инструменты `rag_outline` (карта символов файла/каталога/glob),
  `rag_related` (соседние и похожие чанки вокруг `path:line`) и `rag_diff` (git-изменения и
  расхождение диска с индексом, опциональный поиск только по изменённым файлам); `rag_stats`
  (оценка экономии токенов по `%LOCALAPPDATA%\npu-rag\mcp_usage.jsonl`, та же оценка в мониторе
  и строке `token_savings` в `rag_status`); адаптивный flush sidecar при бэкфилле (≥16 строк и
  ~5% новых либо устаревание 60 с + финальный flush); `rag_read.max_bytes` по умолчанию 1 МБ на
  выбранный диапазон (`NPU_RAG_READ_MAX_BYTES`); монитор с историей/алертами и оценкой экономии
  (`tools/monitor_core.py`); 201 тест OK.

## Структура

```text
phoenix-mcp/
  PLAN.md                      # полный план (этапы 1–3, сверх плана, верификация, риски)
  server/npu_rag_mcp/
    __main__.py                # точка входа MCP stdio
    mcp.py                     # JSON-RPC (legacy): initialize, tools/list, tools/call, extra_workspaces
    chunker.py                 # чанкинг, иерархия символов, нормализация camelCase
    store.py                   # SQLite: files, chunks, FTS5, BM25, rerank_cache, meta (embed_*)
    vectors.py                 # sidecar vectors.bin (NPUVEC1): fp16-строки + chunk ids
    embeddings.py              # EmbeddingService: фоновый бэкфилл, sync модели, /search, /rerank, for_workspace
    engine_client.py           # HTTP-клиент npu-encoder + lock + автостарт демона (+reranker флаги)
    tokenizer_client.py        # обёртка над persistent tokenizer helper (stdio JSON-lines)
    indexer.py                 # обход workspace, инкрементальная индексация, live-reindex для поиска
    search.py                  # BM25 + vector RRF + rerank, кросс-workspace поиск, сниппеты, fallback
    outline.py                 # rag_outline: карта символов файлов/каталогов с диапазонами строк
    related.py                 # rag_related: соседние и похожие чанки вокруг path:line
    diff.py                    # rag_diff: git status/diff + расхождение диска с индексом, поиск по diff
    usage.py                   # примерная оценка экономии токенов по JSONL вызовов MCP
    cleanup.py                 # общий read-only детектор осиротевших индексов
    doctor.py                  # read-only чек-лист OK/WARN/FAIL
    ignore.py                  # .npuignore: gitignore-совместимый матчер (stdlib-only)
    config.py                  # пути, лимиты, env, реестры моделей (MODEL_SPECS / RERANKER_SPECS)
  server/tokenizer_helper.py   # helper на fastflow Python: tokenizers (embed + rerank-шаблон)
  engine/                      # C++ движок и AIE2-кернелы (этап 2)
    CMakeLists.txt             # таргеты движка; third_party пути (без ../npu)
    third_party/xrt/           # вендоренные XRT headers + xrt_coreutil.{lib,def,dll}
    third_party/npu_xdna/      # вендоренный npu_xdna_bridge (для gemm_bench/ctx_probe)
    src/embed.{h,cpp}          # выбор модели по config.json model_type (bert/qwen3)
    src/npu_ctx.{h,cpp}        # XRT-драйвер: один hw_context, 12 instr BO, 6-арг. ABI
    src/e5.{h,cpp}             # e5-small forward (хост-часть + NPU GEMM)
    src/qwen3.{h,cpp}          # Qwen3Core (embed+rerank), AVX2/ThreadPool host, RMSNorm/RoPE/GQA/SwiGLU, SmoothQuant
    src/search.{h,cpp}         # POST /search: mmap sidecar + AVX2+F16C cosine top-k
    src/main.cpp               # демон npu-encoder: /health /embed /search /rerank /shutdown
    src/http.{h,cpp}, json.*, safetensors.*
    kernels/gemm_i8_unified.py # единый параметрический PDI-кернел v2: 12 режимов на пресет
                               # (--preset e5-small | qwen3-embedding-0.6b), BM=1/4, RTP-план
    kernels/gemm_i8_batched.py # standalone-кернел для замеров форм (gemm_bench)
    kernels/build_kernels.py   # пресеты из gemm_i8_unified.py; unified (параллельно) / standalone
    tools/unified_bench.cpp    # verify всех 12 режимов (ones+full) + замеры + switch cost
    tools/gemm_bench.cpp       # verify (strict, полная матрица) + kernel-only/e2e замеры
    tools/ctx_probe.cpp        # лимит hw_context и цена смены контекста
    tools/verify_e5.py         # сверка e5-small с numpy fp32-эталоном (fastflow)
    tools/bench_e5_http.py     # латентность e5 /embed по HTTP (median/p90)
    tools/e5_reference.py      # numpy-эталон e5-small (без torch)
    tools/verify_qwen3.py      # сверка Qwen3-Embedding-0.6B с fp32-эталоном
    tools/bench_qwen3_http.py  # латентность Qwen3 /embed по HTTP (median/p90)
    tools/qwen3_reference.py   # numpy fp32-эталон Qwen3-Embedding-0.6B
    tools/calibrate_qwen3.py   # офлайн SmoothQuant-калибровка -> smoothquant.bin (BF16)
    tools/verify_search.py     # сверка POST /search с numpy fp32 (порядок/score/ошибки) + латентность
    tools/verify_reranker.py   # сверка POST /rerank (Qwen3-Reranker) с numpy fp32-эталоном
    tools/qwen3_reranker_reference.py # numpy fp32-эталон реранкера (без torch)
    tools/bench_rerank_http.py # латентность /rerank по HTTP (20 пар, длины 128..512, median/p90)
    tools/verify_mcp_hybrid.py # сквозная проверка MCP: автостарт, бэкфилл, гибрид/RRF, path, инкремент
    tools/verify_mcp_rerank.py # сквозная проверка MCP+reranker: shared ctx, RRF→rerank, fallback, замеры
    tools/bench_mcp_long_chunks.py # пропускная способность бэкфилла на 512-токенных чанках
  tests/                       # unittest: чанкер, индекс/поиск, sidecar/эмбеддинги, rerank, smoke MCP
  tools/opencode_monitor.pyw   # маленькое окно статистики npu-rag с иконкой в трее (stdlib tkinter+ctypes)
  tools/monitor_core.py        # non-GUI логика монитора: история, алерты, экономия токенов, доктор
  tools/start_rag.py           # поднять/проверить фоновый npu-encoder (Qwen3 + reranker) для лаунчера
  docs/RESULTS.md              # результаты и замеры с квалификаторами
```

## Сборка

Предварительные требования: Windows 11 x64 с NPU-драйвером (XRT), Visual Studio 2022 (MSVC) + CMake, Python 3.13 в `$HOME\fastflow` с `numpy`, `tokenizers` и `aie.iron` (для сборки кернелов). Всё нужное для C++ и рантайма (XRT, `npu_xdna_bridge`) вендорено в `engine/third_party/` — соседний репозиторий `../npu` не требуется.

### Модели

Каталог `models/` не входит в git (`.gitignore`); положите туда HF-снапшоты (`model.safetensors`, `config.json`, `tokenizer.json` и остальные файлы модели):

| Модель | Каталог по умолчанию | Назначение |
|---|---|---|
| `multilingual-e5-small` | `models\multilingual-e5-small` | эмбеддинги, dim 384 (альтернатива) |
| `Qwen3-Embedding-0.6B` | `models\Qwen3-Embedding-0.6B` | эмбеддинги по умолчанию в MCP, dim 1024 |
| `Qwen3-Reranker-0.6B` | `models\Qwen3-Reranker-0.6B` | реранкер (стадия RRF → rerank) |

Пути переопределяются флагами `--model-dir`/`--reranker-dir`/`--kernels-dir` у демона или переменными окружения (см. ниже). Веса квантуются в int8 per-channel при загрузке в память; отдельный конвертер не нужен.

### Кернелы AIE2

```powershell
$env:NPU_RUNTIME = 'xrt'   # обязательно: без него aiecc не добавит DDR-офсет 0x80000000
& "$HOME\fastflow\Scripts\python.exe" engine\kernels\build_kernels.py --kind unified
#   -> engine\build\kernels\gemm_i8_e5u_64x64x32.xclbin + gemm_i8_e5u_m00..m11.bin
& "$HOME\fastflow\Scripts\python.exe" engine\kernels\build_kernels.py `
    --preset qwen3-embedding-0.6b --kind unified
#   -> engine\build\kernels\gemm_i8_q3u_64x64x32.xclbin + gemm_i8_q3u_m00..m11.bin
```

Параметры `build_kernels.py`:

| Параметр | Значения / по умолчанию | Смысл |
|---|---|---|
| `--preset` | `e5-small`, `qwen3-embedding-0.6b`; по умолчанию `e5-small` | набор из 12 форм (4 слоя × M=64/256/512) |
| `--kind` | `unified` (по умолчанию), `standalone` | `unified` — один PDI для демона (`gemm_i8_*u_64x64x32.xclbin` + `m00..m11.bin`); `standalone` — по одному xclbin/bin на форму для `gemm_bench` |
| `--force` | флаг | пересобрать, даже если артефакты уже есть |
| `--out-dir` | `engine\build\kernels` | каталог вывода |

### C++ движок

```powershell
cmake -S engine -B engine\build\win -G "Visual Studio 17 2022" -A x64
cmake --build engine\build\win --config Release --target npu_encoder unified_bench gemm_bench ctx_probe
```

| Цель CMake | Артефакт | Назначение |
|---|---|---|
| `npu_encoder` | `engine\build\win\Release\npu-encoder.exe` | HTTP-демон эмбеддингов и реранкера |
| `unified_bench` | `engine\build\win\Release\unified_bench.exe` | strict-верификация и замеры 12 режимов unified-кернела |
| `gemm_bench` | `engine\build\win\Release\gemm_bench.exe` | верификация/замер одной формы standalone-кернела |
| `ctx_probe` | `engine\build\win\Release\ctx_probe.exe` | проверка лимита `hw_context` и цены смены контекста |

CMake сам копирует `xrt_coreutil.dll` рядом с каждым `.exe`.

## Запуск и параметры

### Вариант 1 — через OpenCode (штатный)

MCP-сервер запускается OpenCode как локальный stdio-процесс; демон `npu-encoder` MCP поднимает сам при первом запросе (если включён автозапуск). Конфиг MCP (`command`, `cwd`, `environment`, `protocol`) — в разделе [«Подключение в OpenCode (V2)»](#подключение-в-opencode-v2). В `environment` можно задать любые `NPU_RAG_*` из таблиц ниже (значения строками). Проверка подключения: `opencode mcp list` → `connected`.

### Вариант 2 — MCP вручную (stdio)

```powershell
cd <repo>
$env:NPU_RAG_HOME = "$env:TEMP\npu-rag-test"   # изоляция индекса/лога/лока (необязательно)
$env:NPU_RAG_EMBED = "0"                       # чисто лексический режим, без демона
& "$HOME\fastflow\Scripts\python.exe" server\npu_rag_mcp\__main__.py
```

Процесс читает JSON-RPC из stdin и пишет ответы в stdout (логи — в stderr). Для интерактивной работы запускайте его через MCP-клиент/OpenCode; smoke-тест `tests/test_mcp_smoke.py` показывает обмен. Без `NPU_RAG_EMBED=0` сервер сам поднимет демон (см. вариант 3) на `NPU_RAG_ENGINE_URL` (по умолчанию `http://127.0.0.1:17653`) с моделью `NPU_RAG_EMBED_MODEL` (по умолчанию `qwen3-embedding-0.6b`).

### Вариант 3 — демон `npu-encoder` вручную

Команды выполняются из корня репозитория.

```powershell
# 0) справка по флагам
engine\build\win\Release\npu-encoder.exe --help

# 1) e5-small, только эмбеддинги (1 hw_context)
Start-Process engine\build\win\Release\npu-encoder.exe `
  -ArgumentList "--model-dir","models\multilingual-e5-small","--no-reranker","--port","17653"

# 2) Qwen3-Embedding, только эмбеддинги
Start-Process engine\build\win\Release\npu-encoder.exe `
  -ArgumentList "--model-dir","models\Qwen3-Embedding-0.6B","--no-reranker","--port","17653"

# 3) Qwen3-Embedding + Qwen3-Reranker на общем hw_context (npu_contexts=1)
Start-Process engine\build\win\Release\npu-encoder.exe `
  -ArgumentList "--model-dir","models\Qwen3-Embedding-0.6B","--reranker-dir","models\Qwen3-Reranker-0.6B","--port","17654"

# 4) e5-small + Qwen3-Reranker (2 hw_context)
Start-Process engine\build\win\Release\npu-encoder.exe `
  -ArgumentList "--model-dir","models\multilingual-e5-small","--reranker-dir","models\Qwen3-Reranker-0.6B","--port","17654"

# 5) без флагов: модель по умолчанию — e5-small (models\multilingual-e5-small),
#    реранкер подхватится сам, если существует models\Qwen3-Reranker-0.6B; порт 17653
Start-Process engine\build\win\Release\npu-encoder.exe

# health и остановка
Invoke-RestMethod http://127.0.0.1:17653/health | ConvertTo-Json -Depth 5
Invoke-RestMethod -Method Post http://127.0.0.1:17653/shutdown
```

Флаги демона (CLI перекрывает одноимённые env-переменные):

| Флаг | По умолчанию | Смысл |
|---|---|---|
| `--model-dir DIR` | `models\multilingual-e5-small` (env `NPU_RAG_MODEL_DIR`) | каталог модели эмбеддингов; тип определяется по `config.json` (`bert` → e5, `qwen3` → Qwen3); каталог реранкера как `--model-dir` отвергается |
| `--reranker-dir DIR` | `models\Qwen3-Reranker-0.6B` (env `NPU_RAG_RERANKER_DIR`) | явно включить реранкер; если каталога нет — выход с кодом 1 |
| `--no-reranker` | — (флага нет) | не загружать реранкер (env `NPU_RAG_RERANK=0`); без флага и явного каталога демон сам загрузит реранкер, только если каталог по умолчанию существует |
| `--kernels-dir DIR` | `engine\build\kernels` (env `NPU_RAG_KERNELS_DIR`) | каталог с `gemm_i8_*_64x64x32.xclbin` и `m00..m11.bin` |
| `--host HOST` | `127.0.0.1` (env `NPU_RAG_ENGINE_HOST`) | адрес прослушивания |
| `--port N` | `17653` (env `NPU_RAG_ENGINE_PORT`) | порт; MCP-клиент должен указывать тот же порт в `NPU_RAG_ENGINE_URL` |
| `--help`, `-h` | — | краткая справка |

Важно: у самого демона модель по умолчанию — **e5-small**, а MCP при автозапуске всегда передаёт явные `--model-dir` (из `NPU_RAG_EMBED_MODEL`, по умолчанию Qwen3-Embedding-0.6B), `--kernels-dir`, `--host`, `--port`, а также `--reranker-dir` (если реранкер включён и каталог есть) или `--no-reranker`. Автозапуск работает без окна консоли; stdout/stderr демона пишутся в `%LOCALAPPDATA%\npu-rag\engine.log` (или `NPU_RAG_HOME\engine.log`). Запуск вручную через `Start-Process` открывает окно консоли — это нормально; останавливать демон нужно через `POST /shutdown` (закрытие окна во время запроса прерывает его). При ручном запуске на порту 17653 не держите параллельно другой `npu-encoder`: занятый порт даёт `FAILED to listen`. `/health` при e5-small: `weight_bos=48, weight_bytes=21233664`; при Qwen3-Embedding: `dim=1024, layers=28, weight_bos=112, weight_bytes=440401920, smoothquant=true|false` (наличие/загрузка `smoothquant.bin`, отсутствие файла — прежнее поведение); с реранкером добавляется блок `reranker` (тоже с `smoothquant`) и `npu_contexts=1` (Qwen3) или `2` (e5).

### Монитор статистики в трее

Маленькое окно только со статистикой npu-rag (движок, модель эмбеддингов и модель реранкера, индекс и покрытие векторов, запросы из `engine.log`, память/CPU процессов npu-rag). В карточке **WORKSPACE** показаны все проекты из папки `IdeaProjects` (включая ещё не проиндексированные — с пометкой «не индексирован») и все найденные индексы из `%LOCALAPPDATA%\npu-rag\indexes\*` (имя, файлы/чанки, покрытие векторов, `⚠` при неполном покрытии или несовпадении модели/dim); список прокручивается колесом мыши, если проектов больше шести. Клик по строке переключает выбранный workspace, и карточка «ИНДЕКС»/проверка конфигурации сразу обновляются для него; для неиндексированного проекта показывается «индекс не найден» и подсказка запустить `rag_index`. `--workspace DIR` задаёт стартовый выбранный workspace, но список всё равно показывает все проекты/индексы. Для запросов `search`/`embed`/`rerank` показываются среднее, `p50`/`p90`/`p99` и тренд последних задержек (спарклайн). Карточка «Проверка конфигурации» сверяет ожидаемые по env `NPU_RAG_EMBED_MODEL`/`NPU_RAG_RERANK*` модели и dim с `/health` и метаданными индекса (расхождение модели/размерности, незагруженный реранкер, лишние NPU-контексты), а также показывает сводку и проблемы того же read-only чек-листа, что и `rag_doctor` (`rag_doctor: OK/WARN/FAIL · N OK · M WARN · K FAIL`): workspace, индекс, модель/каталог модели, реранкер, `engine.exe`, кернелы, `tokenizer_helper.py`, python с `tokenizers` (проверка кэшируется на 60 с), `/health`, покрытие эмбеддингов, sidecar, `engine.lock`, ошибки в хвосте `engine.log`, свободное место на диске (<1 ГБ — FAIL, <5 ГБ — WARN). Проверки вынесены в `server/npu_rag_mcp/doctor.py` и переиспользуются монитором без `RAGServer`. Кэш реранкера показывает заполнение лимита (`NPU_RAG_RERANK_CACHE_MAX`), долю повторно использованных записей и время последнего попадания. Карточка «ИНДЕКС» показывает `.npuignore` (наличие, число правил, предупреждение при изменении после последней индексации) и состояние пустого/перестраиваемого индекса (`rebuild`/скан); осиротевшие индексы (workspace не найден) помечаются в списке WORKSPACE с суммарным размером как кандидаты на `rag_cleanup`, а в «ПРОВЕРКЕ КОНФИГУРАЦИИ» предупреждает про неполное покрытие векторов/отсутствующий `vectors.bin`. В таблице запросов выводится счётчик ошибок (HTTP-статусы ≥ 400). Поиск осиротевших индексов идёт через общий read-only детектор `server/npu_rag_mcp/cleanup.py:scan_orphans` — тот же, что используют `rag_cleanup` и строка `orphan_indexes` в `rag_status`; каталоги без `index.sqlite` тоже попадают в список. Окно ограничивается по высоте рабочей области, а содержимое прокручивается колесом мыши или вертикальной полосой прокрутки, если карточки не помещаются на экран. В карточке «ЭКОНОМИЯ ТОКЕНОВ · ОЦЕНКА» показывается примерная экономия по вызовам MCP для выбранного workspace в виде диапазона: `≈4 символа = 1 токен`; для `rag_search` нижняя граница «без MCP» — чтение только лучшего (top-1) файла каждого поиска по одному разу, верхняя — чтение всех уникальных найденных файлов целиком по одному разу; файлы дедуплицируются между вызовами по хэшу пути (повторный поиск не засчитывает те же файлы снова), а вывод повторных поисков всё равно идёт в расход MCP. Остальные инструменты считаются нейтрально; старые записи `rag_search` без списка файлов тоже нейтральны (их baseline нельзя честно дедуплицировать) и показываются отдельной строкой в `rag_stats`; данные копятся в `%LOCALAPPDATA%\npu-rag\mcp_usage.jsonl` (JSONL: `ts`, `ws`, `tool`, `out`, `base`, `files` — хэши путей и размеры, не более 4 МБ хвоста читается монитором/`rag_status`). В карточке «ИСТОРИЯ» (1 ч / 24 ч) показываются сохранённые снимки (движок, ошибки, число чанков/векторов, осиротевшие индексы), а баннер алертов + уведомление в трее сообщают о движке down/up, пустом индексе, остановившемся покрытии векторов, устаревшем `.npuignore`, новых ошибках `engine.log`, `FAIL` в `rag_doctor` и осиротевших индексах (с гистерезисом и кулдаунами). В шапке есть фильтр по workspace и кнопка пауза/продолжить; клик по проверке конфигурации копирует первую проблему в буфер обмена. Вся non-GUI логика вынесена в `tools/monitor_core.py` (её покрывает `tests/test_monitor.py` без tkinter). Только стандартная библиотека: `tkinter` + `ctypes` (`Shell_NotifyIconW`); сервер и движок не меняются. Монитор **read-only**: он не запускает движок, не вызывает NPU и не делает поисковых запросов — только читает `GET /health`, `engine.log`, `index.sqlite`/`vectors.bin` и сведения о процессах.

```powershell
# запуск из терминала (окно; закрытие/сворачивание — в трей, ПКМ по иконке — открыть/обновить/выход)
python tools\opencode_monitor.pyw

# сразу свёрнутым в трей
python tools\opencode_monitor.pyw --start-hidden

# разовый снимок статистики в JSON (для отладки, без окна и трея)
python tools\opencode_monitor.pyw --once
```

Для запуска с рабочего стола без окна консоли используется VBS-лаунчер `NPU-RAG Monitor.vbs` (лежит на рабочем столе): он сначала скрыто запускает `python tools\start_rag.py` (поднимает/проверяет `npu-encoder` с Qwen3-Embedding + Qwen3-Reranker по тем же настройкам/логу, что и MCP-автозапуск), а затем `python tools\opencode_monitor.pyw --start-hidden`. Оба вызова идут через `WScript.Shell.Run` со скрытым окном (`0`), что обходит сломанный на этой машине `pythonw.exe` (падает с `Bad Image / 0xc0000022`). Сам `start_rag.py` — stdlib-only: умеет `--model KEY`, `--no-reranker`, `--timeout SEC`, результат и ошибки пишет в `%LOCALAPPDATA%\npu-rag\launcher.log`.

Сервер не индексирует домашнюю папку и корень диска (`workspace_root()` завершается с ошибкой, если OpenCode запустил MCP из `C:\Users\<user>` без `NPU_RAG_WORKSPACE`), а монитор не показывает такие индексы.

Флаги монитора: `--workspace DIR` (стартовый workspace; по умолчанию корень репозитория; остальные проекты/индексы подхватываются автоматически), `--projects-root DIR` (папка проектов для списка; по умолчанию — ближайшая `IdeaProjects` среди родителей `--workspace`), `--interval SEC` (период обновления, по умолчанию 1.0), `--start-hidden`, `--no-tray` (без иконки, закрытие завершает процесс), `--once`, `--record` (с `--once` — записать снимок в историю; без `--record` `--once` историю не пишет). Сам монитор остаётся read-only: если движок не запущен, окно показывает `выключен` и не активирует его; статистика запросов читается из хвоста `engine.log` (последние 4 МБ) и помечается как `журнал`, пока не появятся новые строки.

Окружение монитора: `NPU_RAG_MONITOR_HISTORY` — путь к JSONL-истории (по умолчанию `%LOCALAPPDATA%\npu-rag\monitor_history.jsonl`, кольцо на 5000 строк, запись не чаще раза в 5 с); `NPU_RAG_MONITOR_ALERTS=0` — выключить баннер/трей-алерты.

### Переменные окружения MCP (читаются при запросах)

| Переменная | По умолчанию | Смысл |
|---|---|---|
| `NPU_RAG_WORKSPACE` | текущий cwd | корень workspace для индекса |
| `NPU_RAG_HOME` | `%LOCALAPPDATA%\npu-rag` | каталог индексов, `engine.lock`, `engine.log` |
| `NPU_RAG_WAIT_SECONDS` | `8` | сколько первый `rag_search` ждёт первичный скан/индекс |
| `NPU_RAG_EMBED` | `1` | `0` — полностью лексический режим (демон не запускается) |
| `NPU_RAG_EMBED_MODEL` | `qwen3-embedding-0.6b` | модель эмбеддингов: `qwen3-embedding-0.6b` (синонимы `qwen3`, полное имя) или `e5-small` (`e5`, `multilingual-e5-small`) |
| `NPU_RAG_EMBED_MAX_TOKENS` | `512` (16..512) | максимум токенов на чанк при эмбеддинге (меньше — быстрее, но с усечением) |
| `NPU_RAG_EMBED_BATCH_CHUNKS` | `16` (1..64) | максимум чанков в одном `POST /embed` бэкфилла |
| `NPU_RAG_EMBED_BATCH_TOKENS` | `2048` (32..8192) | максимум суммарных токенов в одном батче бэкфилла |
| `NPU_RAG_EMBED_RETRY_SECONDS` | `5` | пауза между повторами бэкфилла при недоступном демоне |
| `NPU_RAG_ENGINE_URL` | `http://127.0.0.1:17653` | URL демона для MCP (должен совпадать с портом демона) |
| `NPU_RAG_ENGINE_AUTOSTART` | `1` | разрешить MCP запускать демон |
| `NPU_RAG_ENGINE_START_TIMEOUT` | `30` | таймаут ожидания готовности демона, с |
| `NPU_RAG_ENGINE_HTTP_TIMEOUT` | `300` | таймаут `/embed` (и общего HTTP), с |
| `NPU_RAG_ENGINE_SEARCH_TIMEOUT` | `60` | таймаут `/search`, с |
| `NPU_RAG_ENGINE_QUICK_TIMEOUT` | `0.4` | таймаут `/health`/проб, с |
| `NPU_RAG_ENGINE_EXE` | `engine\build\win\Release\npu-encoder.exe` | путь к демону для автозапуска |
| `NPU_RAG_KERNELS_DIR` | `engine\build\kernels` | каталог кернелов (и для MCP-автозапуска, и для демона) |
| `NPU_RAG_TOKENIZER_PYTHON` | `$HOME\fastflow\Scripts\python.exe` | Python с `tokenizers` для helper-процесса |
| `NPU_RAG_RERANK` | `1` | `0` — выключить стадию реранка (и передать `--no-reranker` демону) |
| `NPU_RAG_RERANK_MODEL` | `qwen3-reranker-0.6b` | ключ реранкера из `RERANKER_SPECS` |
| `NPU_RAG_RERANKER_DIR` | `models\Qwen3-Reranker-0.6B` | каталог модели реранкера |
| `NPU_RAG_RERANK_TOP` | `20` (1..50) | размер пула RRF, отправляемого в `/rerank` |
| `NPU_RAG_RERANK_MAX_TOKENS` | `512` (64..512) | бюджет токенов пары (39 префикс + тело + 9 суффикс); `256` — быстрый режим |
| `NPU_RAG_RERANK_TIMEOUT` | `120` | таймаут `/rerank`, с |
| `NPU_RAG_RERANK_INSTRUCTION` | инструкция из карточки модели | инструкция в шаблоне пары |
| `NPU_RAG_RERANK_CACHE` | `1` | `0` — выключить SQLite-кэш скоров реранкера |
| `NPU_RAG_RERANK_CACHE_MAX` | `10000` (100..1000000) | лимит записей кэша (LRU по `last_used_at`) |
| `NPU_RAG_RERANK_BATCH` | `8` (0..50) | кандидатов в одном `/rerank`-запросе; `0` — один запрос на весь пул |
| `NPU_RAG_RERANK_EARLY_EXIT` | `1` | `0` — выключить ранний выход после уверенного top-1 |
| `NPU_RAG_RERANK_EARLY_MIN_SCORE` | `0.80` | минимальный score top-1 для раннего выхода |
| `NPU_RAG_RERANK_EARLY_MARGIN` | `0.30` | минимальный отрыв top-1 от top-2 (по sigmoid-score) |
| `NPU_RAG_RERANK_BUCKET` | `1` | усечение пар 257..288→256 для упаковки 2×M=256 в M=512 (при `MAX_TOKENS=512`) |
| `NPU_RAG_RERANK_BUCKET_SLACK` | `32` (0..128) | насколько токенов выше 256 допускается усечение тела документа |
| `NPU_RAG_LIVE_REINDEX` | `1` | `0` — выключить быструю доиндексацию изменённых файлов перед `rag_search` |
| `NPU_RAG_GIT_STATUS_TIMEOUT_MS` | `80` (5..2000) | таймаут `git status --porcelain -z` при live-reindex, мс |
| `NPU_RAG_LIVE_REINDEX_COOLDOWN` | `0.5` (0..30) | минимальный интервал между live-reindex проверками, с |
| `NPU_RAG_LIVE_REINDEX_MAX_FILES` | `3` (1..20) | сколько изменённых файлов обновлять синхронно; больше — будить фоновый воркер |
| `NPU_RAG_READ_MAX_BYTES` | `1000000` (1024..50000000) | значение по умолчанию и верхняя граница `rag_read.max_bytes` (лимит применяется к выбранному диапазону строк) |

### Переменные окружения демона/движка

| Переменная | По умолчанию | Смысл |
|---|---|---|
| `NPU_RAG_MODEL_DIR` | `models\multilingual-e5-small` | модель эмбеддингов (альтернатива `--model-dir`) |
| `NPU_RAG_KERNELS_DIR` | `engine\build\kernels` | каталог кернелов |
| `NPU_RAG_RERANKER_DIR` | `models\Qwen3-Reranker-0.6B` | каталог реранкера (как явный `--reranker-dir`) |
| `NPU_RAG_RERANK` | `1` | `0` — не загружать реранкер |
| `NPU_RAG_ENGINE_HOST` | `127.0.0.1` | адрес прослушивания |
| `NPU_RAG_ENGINE_PORT` | `17653` | порт демона |
| `NPU_RAG_THREADS` | `min(hw, 16)` (1..64) | число потоков host-части Qwen3 (attention/нормы/SwiGLU) |
| `NPU_RAG_PROFILE` | не задано | если задано (например, `=1`) — печатать профиль этапов/вызовов NPU в stderr |

## HTTP API и движок

- Демон (`/embed`): тело `{"inputs": [[token_id, ...], ...]}`; ответ содержит `dim` (384 для
  e5-small, 1024 для Qwen3-Embedding-0.6B), `count`, `total_ms`, `npu_ms`, `host_ms`,
  `embeddings` (L2-нормированные; e5 — mean pooling, Qwen3 — last-token pooling). Модель
  определяется по `config.json` (`model_type`: `bert`/`qwen3`). Остановка: `POST /shutdown`.
  `POST /search` (этап 2.4): тело `{"sidecar": "<path>", "query_input_ids": [...], "k": N}` →
  демон эмбеддит запрос, маппит fp16-sidecar (`NPUVEC1`) и возвращает
  `{ok, model, dim, count, k, embed_ms, npu_ms, search_ms, total_ms, results:[{id,score}]}`.
  `POST /rerank` (этап 2.5): тело `{"inputs": [[token_id, ...], ...]}` (1..512 токенов на пару,
  до 4096 пар; шаблон `instruction/query/document` и усечение — на стороне Python) →
  `{ok, model, count, total_ms, npu_ms, host_ms, scores, logit_diffs}`: логиты `yes` (9693) и
  `no` (2152) на последней позиции, `score = sigmoid(yes_logit − no_logit)`. Невалидный ввод
  или отсутствие реранкера — 400, сбой NPU — 500.
- **Реранкер в демоне (этап 2.5):** `Qwen3-Reranker-0.6B` использует тот же unified-кернел
  Qwen3 (12 режимов, тайл 64×64×32) и общий декодер `Qwen3Core`. С `Qwen3-Embedding-0.6B`
  обе модели живут на **одном `hw_context`** (`npu_contexts:1`, `initialize`/`load_with_ctx`),
  `/health` содержит блок `reranker` (`model`, `modes=12`, `contexts=1`, `weight_bos=112`,
  `max_pos=512`, `true_token_id`/`false_token_id`, `loaded`, `init_ms`). Флаги и env демона —
  в таблицах выше. С `e5-small` реранкер тоже работает, но занимает второй контекст
  (`npu_contexts:2`). Каталог реранкера нельзя выбрать как модель эмбеддингов: движок отвергает
  `CrossEncoder/LogitScore`-каталог для `--model-dir`, а в MCP реестры `MODEL_SPECS` и
  `RERANKER_SPECS` раздельны. Токенный бюджет пары: `NPU_RAG_RERANK_MAX_TOKENS=512` по
  умолчанию (префикс 39 + тело ≤464 + суффикс 9, полный контекст модели); `256` — быстрый
  режим (~2.2× меньше M=512-групп: 20×256 ≈ 1.85 с против 20×512 ≈ 3.98 с после этапа 2.9) ценой усечения
  длинных документов. С этапа 2.19 при обрезке длинного документа под `body_max` (464) или
  bucket-бюджет (256) сохраняются начало и конец чанка (`70%` токенов + разделитель
  `\n...\n` + `30%`), чтобы не терять `return`/выводы в хвосте. С этапа 2.7 (MCP-сторона):
  скоры пар кэшируются в `index.sqlite`
  (`rerank_cache`, ключ включает query, текст документа, модель, инструкцию, бюджет и
  bucket-настройки), реранж идёт батчами с ранним выходом при уверенном top-1, а пары
  длиной 257..288 токенов мягко усекаются по телу документа до 256, чтобы две пары
  упаковались в один M=512-проход (суффикс ассистента/голова скоринга не трогаются).
- **SmoothQuant Qwen3 (этап 2.18):** движок опционально читает
  `<model-dir>/smoothquant.bin` (magic `NPUSQ1\0\0`, little-endian header `version/layers/
  hidden/q_dim/ffn/resv`, далее BF16-векторы `qkv[hidden]`, `o[q_dim]`, `gateup[hidden]`,
  `down[ffn]` на слой; 401 440 Б для 28 слоёв). Веса квантуются после умножения колонок на
  `s_j`, обратные `1/s_j` вшиваются в RMSNorm-веса QKV/gate-up и применяются к `ctx` перед
  O-проекцией и к SwiGLU перед down-проекцией; веса/активации остаются per-channel/per-row
  int8, ABI/BO/скорость NPU не меняются. `/health` отдаёт `smoothquant: true|false` для
  эмбеддинга и реранкера; файл необязателен и при отсутствии даёт прежний режим. Калибровка
  (numpy+tokenizers, `fastflow`):
  `python engine\tools\calibrate_qwen3.py --model-dir models\Qwen3-Embedding-0.6B --max-tokens 4096 --max-len 256 --batch-tokens 512`
  и аналогично для `Qwen3-Reranker-0.6B` (`--max-len 512`).
- Токенизация и префиксы — на стороне Python (`fastflow` + `tokenizers`): e5 —
  `query: `/`passage: `; Qwen3 — query-инструкция из
  `config_sentence_transformers.json` (`"Instruct: Given a web search query, retrieve relevant
  passages that answer the query\nQuery:"`), документы без префикса. MCP вызывает
  `server/tokenizer_helper.py` как постоянный подпроцесс (JSON-lines по stdio); сам MCP
  остаётся stdlib-only.
- Единый кернел: один PDI + 12 instruction streams на одном `hw_context` (обход лимита WDDM
  5 контекстов и ~1.3 мс/launch на смену контекста); per-mode поток инструкций выбирается на
  каждом запуске, смена режимов стоит ≈0. 6-буферный ABI `(opcode, instr, ninst, A, B, C)`.
  Для Qwen3 тайл `64×64×32` (n=64 не поместился в память программы ядра, переполнение 432 Б).
- Веса моделей загружаются один раз при старте: e5 — 48 int8 BO (21 МБ), Qwen3 — 112 int8 BO
  (440 МБ) на модель (+112/440 МБ у реранкера); Qwen3-эмбеддинг и реранкер делят один
  `hw_context`, `weight_bos`/`weight_bytes`/`npu_contexts` видны в `/health`.
- Python MCP-сервер — только stdlib (3.13 из `fastflow`), внешних зависимостей нет;
  `tokenizers`/`numpy` нужны только `server/tokenizer_helper.py` (отдельный процесс) и
  инструментам `engine/tools/*` для сверки/замеров.

## Инструменты MCP

| Инструмент | Аргументы | Что делает |
|---|---|---|
| `rag_search` | `query`, `k` (1–20, по умолчанию 8), `path?`, `extra_workspaces?` (массив путей уже проиндексированных workspace), `mode?` (`hybrid`/`lexical`/`semantic`), `min_score?` (0..1, отсечка по rerank-score), `glob?` (fnmatch-фильтр путей, например `src/**/*.py`), `max_chars?` (макс. размер сниппета) | Гибридный поиск: BM25-кандидаты + векторные кандидаты (`POST /search`) → RRF → rerank (`POST /rerank`, пул `NPU_RAG_RERANK_TOP`, по умолчанию 20 → top-k) → сниппеты `path:start-end`; при `extra_workspaces` — общий RRF и один реранк по всем workspace с метками `[workspace]`; `path` может начинаться с метки workspace (`other_repo/src/...`) — тогда поиск идёт только по нему с обрезанным префиксом; `mode=lexical` — только BM25, `mode=semantic` — только векторы (при недоступных векторах — fallback на BM25); `min_score` отсекает результаты ниже порога (только когда rerank активен); `glob` фильтрует результаты по пути; `max_chars` обрезает тело сниппета; при недоступном движке/нет векторов — лексический BM25, при отключённом/недоступном реранкере — порядок RRF; не более 3 чанков одного файла в начале выдачи (излишек переносится в хвост) |
| `rag_index` | `paths?` (файлы/папки от корня workspace), `force?`, `rebuild?` | Запускает фоновую инкрементальную переиндексацию (чанки + эмбеддинги), отвечает сразу; `rebuild=true` — сброс строк индекса и sidecar с полной переиндексацией workspace |
| `rag_status` | — | Путь индекса, файлы/чанки, прогресс, покрытие эмбеддингов (модель/dim/векторы/фаза), sidecar, статус движка, конфиг реранкера и загружен ли он; при наличии осиротевших индексов — строка `orphan_indexes: N (X MB) · run rag_cleanup with confirm=true` (общий детектор с `rag_cleanup` и монитором); при наличии истории вызовов — строка `token_savings: ~A..~B tokens (P1..P2%) · mcp=… vs baseline=…` (диапазон: низ — top-1 файл на поиск, верх — все уникальные найденные файлы; та же оценка, что в мониторе) |
| `rag_read` | `path` (относительно корня workspace), `start?`, `end?` (1-based, включительно), `max_bytes?` (1 КБ–1 МБ, по умолчанию 1 МБ; максимум настраивается через `NPU_RAG_READ_MAX_BYTES`) | Возвращает текст файла с номерами строк (`{i}: {line}`) и заголовком `rel:start-end · N lines · size bytes`; отказывает для путей вне workspace и бинарных файлов; лимит `max_bytes` применяется к выбранному диапазону строк (файлы больше лимита читаются частями через `start`/`end`); пустой файл — `(empty file)`; диапазон за пределами файла обрезается |
| `rag_outline` | `path?` (файл или каталог), `glob?` (fnmatch путей), `max_files?` (1–100, по умолчанию 20), `max_symbols?` (1–500, по умолчанию 120) | Компактная карта символов на базе того же детектора, что и чанкер (классы/функции/структуры/заголовки Markdown; полная цепочка `Class.method` / `ns::Class::Method` / `Title > Section`) с диапазонами строк `L{start}-{end}` и текстом объявления; без `path` берёт проиндексированные файлы (с `glob`), бинарники и файлы > 1 МБ пропускает с пометкой; заголовок `rag_outline: N file(s) · M symbol(s)`; экономит контекст перед `rag_read` |
| `rag_related` | `path` (файл в workspace), `line?` (1-based; по умолчанию первый чанк), `k?` (1–20, по умолчанию 6), `neighbors?` (0–10, по умолчанию 2), `mode?` (`hybrid`/`lexical`/`semantic`), `max_chars?` | Находит чанк индекса, содержащий `line` (или ближайший к ней), показывает исходный чанк, до `neighbors` соседних чанков того же файла до/после и до `k` похожих чанков из индекса (BM25 + опционально векторы → RRF, без самого источника и соседей); если файл ещё не проиндексирован — сообщение `no indexed chunks`; удобно для контекста вокруг `path:start-end` без `rag_read` |
| `rag_diff` | `mode?` (`all`/`git`/`index`, по умолчанию `all`), `base?` (git ref, например `HEAD~1`), `query?`, `k?` (1–50, по умолчанию 10) | Показывает изменения: git worktree (`git status`, либо `git diff` от `base`, плюс untracked) и/или расхождение диска с индексом (`new`/`modified`/`deleted` по mtime/size и списку индексируемых файлов); с `query` ищет совпадения строк только по изменённым файлам на диске (case-insensitive, до `k` строк) — удобно для review и проверки, что индекс не устарел |
| `rag_doctor` | — | Read-only чек-лист OK/WARN/FAIL: workspace, индекс, модель эмбеддингов и каталоги, статус движка (`/health`), tokenizer helper, покрытие эмбеддингов, sidecar, хвост `engine.log` на ошибки, место на диске; вердикт в первой строке |
| `rag_cleanup` | `confirm?` (по умолчанию `false`) | Ищет осиротевшие индексы workspace в `%LOCALAPPDATA%\npu-rag\indexes\*` общим read-only детектором `cleanup.scan_orphans` (workspace из меты БД больше не существует; каталоги без БД/с пустой метой тоже считаются осиротевшими); по умолчанию dry-run — только список; `confirm=true` удаляет только осиротевшие каталоги; текущий workspace никогда не удаляется |
| `rag_stats` | `all_workspaces?` (по умолчанию `false` — только текущий workspace) | Сводка примерной экономии токенов из `NPU_RAG_HOME/mcp_usage.jsonl`: вызовы, поиски и число уникальных файлов; `mcp=~N` против `baseline=~L..~U` (диапазон: низ — чтение только top-1 файла каждого поиска, верх — всех уникальных найденных файлов, файлы дедуплицируются между вызовами), сэкономлено/перерасход и процент, период, разбивка по инструментам; старые записи без списка файлов считаются нейтральными и отмечаются `legacy_records`; только чтение, оценка ~4 символа/токен |

Особенности:
- запрос нормализуется: `camelCase` / `HTTPResponse` разбиваются на части, `snake_case` режется
  токенизатором FTS5; стоп-слова (en/ru) отбрасываются; сначала `AND`, при нехватке — добор `OR`;
- чанки ~80 строк с overlap 15, стараются заканчиваться на пустой строке, начале символа или
  закрытии блока (`}` / `end`);
- заголовок чанка — полная иерархия символов: `Class.method` (Python/Java/JS/...),
  `ns::Class::Method` (C/C++/Rust/...), для Markdown — цепочка заголовков через ` > `
  (`Title > Section`); для середины длинной функции цепочка сохраняется, а для
  нескольких коротких символов в одном чанке перечисляются до 3 верхнеуровневых
  через ` | ` (например, `foo | bar`);
- индексация: `git ls-files --cached --others --exclude-standard` (если есть `.git`), иначе обход;
  игнорируются `third_party`, `node_modules`, `build`, `target`, `bin`, `out`, `.venv`, бинарники,
  lock-файлы и файлы > 1 МБ; файл `.npuignore` в корне workspace (gitignore-синтаксис: `*`,
  `**`, `?`, `/`, каталоги с `/` на конце, `!`-исключения, последнее правило побеждает)
  исключает файлы из индексации и live-reindex — уже проиндексированные, но теперь игнорируемые
  файлы удаляются из индекса при следующем скане;
- индекс лежит вне репозитория: `%LOCALAPPDATA%\npu-rag\indexes\<hash workspace>\index.sqlite`
  (переопределяется `NPU_RAG_HOME`), workspace — env `NPU_RAG_WORKSPACE` или текущий cwd;
- при старте сервер мгновенно отвечает и запускает фоновый incremental-скан; первый `rag_search`
  ждёт готовности индекса не дольше `NPU_RAG_WAIT_SECONDS` (по умолчанию 8 с);
- stdout — только JSON-RPC в UTF-8 (не зависит от кодовой страницы консоли Windows), логи — в stderr.
- `rag_search` в гибридном режиме: BM25 (AND, добор OR) + векторные кандидаты через
  `/search` → RRF `1/(60+rank)`; при включённом реранкере пул RRF (≥ k и
  `NPU_RAG_RERANK_TOP=20`) прогоняется через `POST /rerank` (`sigmoid(yes−no)`), результаты
  сортируются по score, в выдачу идут top-k с метками `rr #N + rrf #N`; в заголовке видны
  `rerank <model> <pool>→<k> [tok …, engine …, npu …, host …]`, покрытие/модель/тайминги
  векторов и метки `bm25 #N` / `vec score #N`. При отсутствии векторов или сбое движка
  выдача лексическая; при отключённом/отсутствующем реранкере или ошибке `/rerank` —
  порядок RRF и `rerank unavailable: <причина>` в заголовке.
- Кросс-проектный поиск (`rag_search.extra_workspaces`): в параметр передаётся список путей
  других **уже проиндексированных** workspace (абсолютных или относительно текущего; до 8
  штук). Сервер открывает их `index.sqlite`/`vectors.bin` только на чтение, использует общий
  tokenizer/движок и закрывает временные соединения после поиска; live-reindex для чужих
  workspace не запускается. Перед векторным поиском модель/dim и версия sidecar чужого
  workspace сверяются с основным (`EmbeddingService.vector_identity()`) — несовместимый
  индекс сразу получает `note:` и участвует только в BM25, без лишней токенизации и
  HTTP-запроса `/search`. BM25- и векторные кандидаты всех workspace фьюзятся общим RRF с
  пространством ключей `(workspace, local_chunk_id)` (локальные id чанков не сталкиваются),
  затем общий пул один раз прогоняется через реранкер (в документ добавляется имя workspace).
  В заголовке — `workspaces=N (label, ...)`, в выдаче — префикс `[label]` у каждого сниппета.
  Текущий/дублирующийся workspace, несуществующие/непроиндексированные пути, домашний/корневой
  каталог пропускаются с `note: skipped ...`; при отсутствии векторов используется
  round-robin лексический merge. Без `extra_workspaces` формат ответа не меняется.

### Эмбеддинги и движок (этапы 2.4–2.6)

- Модель по умолчанию — `qwen3-embedding-0.6b` (dim 1024); `NPU_RAG_EMBED_MODEL=e5-small`
  переключает на e5-small (dim 384). Смена модели/формата — sidecar и метаданные
  сбрасываются, все чанки переэмбеддятся (в фоне).
- `NPU_RAG_EMBED=0` — полностью лексический режим (движок не запускается); также работает
  без демона: при недоступном движке поиск идёт по BM25, а воркер повторяет попытки с
  backoff и досчитывает векторы позже (backfill).
- Демон один на машину: адрес `NPU_RAG_ENGINE_URL`, автозапуск при первом вызове инструмента,
  cross-process lock `%LOCALAPPDATA%\npu-rag\engine.lock` и лог `engine.log` (или в
  `NPU_RAG_HOME`); таймауты и параметры бэкфилла — в таблицах переменных окружения выше.
- Sidecar `vectors.bin` лежит рядом с `index.sqlite`: заголовок `NPUVEC1` (version, dim,
  count), fp16-строки (L2-нормированные), int64 chunk id; запись атомарная (tmp +
  `os.replace`, демон маппит с `FILE_SHARE_DELETE`). Метаданные `embed_model`, `embed_dim`,
  `embed_version`, `embed_count`, `embed_updated_at` — в SQLite `meta`.
- Реранкер (этап 2.5): включён по умолчанию, если найден `models/Qwen3-Reranker-0.6B`;
  `rag_status` показывает конфиг (`rerank: enabled/disabled · model · top · max_tokens · dir`)
  и состояние движка (`rerank_engine: loaded (modes=12, contexts=1, shared_context=True, ...)`).
  Env-параметры реранка — в таблице выше. Реранкер никогда не выбирается как модель эмбеддингов
  (`RERANKER_SPECS` отдельно).
- Скорость: короткие чанки пакуются в общий M-проход (десятки chunks/s), длинные
  512-токенные — ~1.8 chunks/s (e5) / ~3.0 chunks/s (Qwen3 после оптимизации host-части,
  этап 2.5; см. `docs/RESULTS.md`); для первого бэкфилла большого репозитория это минуты,
  поиск при этом доступен сразу (лексический, затем частично гибридный по мере покрытия).
  Запрос по умолчанию с реранком top-20 на замерах этапа 2.6 занимал ~1.4–1.5 с (MCP
  roundtrip); после этапа 2.9 host-часть перекрыта NPU (double-buffer pipeline): `/rerank`
  20×512 ≈ 3.98 с (2.6: 5.33 с; 2.5: 6.52 с), 20×256 ≈ 1.85 с, 20×128 ≈ 0.95 с. Без
  реранка (или с `NPU_RAG_RERANK=0`) — ~55 мс на Qwen3-эмбеддинг запроса.
- Пути к исполняемым файлам, кернелам и Python переопределяются переменными
  `NPU_RAG_ENGINE_EXE`, `NPU_RAG_KERNELS_DIR`, `NPU_RAG_TOKENIZER_PYTHON` (см. таблицу выше).

## Подключение в OpenCode (V2)

Добавьте в `~/.config/opencode/opencode.jsonc` (или в проектный `opencode.jsonc`):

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
        "protocol": "legacy",
        "environment": {
          "NPU_RAG_EMBED_MODEL": "qwen3-embedding-0.6b",
          "NPU_RAG_RERANK": "1",
          "NPU_RAG_RERANK_TOP": "20",
          "NPU_RAG_RERANK_MAX_TOKENS": "512"
        }
      }
    }
  }
}
```

- `<fastflow>` — каталог fastflow Python (обычно `$HOME\fastflow`), `<repo>` — каталог этого репозитория; в JSON обратные слэши удваиваются (`\\`);
- `environment` необязателен: значения строковые, можно задать любые `NPU_RAG_*` из таблиц в разделе «Запуск и параметры»; наследуется и окружение самого OpenCode;
- `cwd` не задан → OpenCode запускает сервер в каталоге проекта, индекс привязан к workspace (можно зафиксировать, например `"cwd": "<repo>"`);
- `protocol: "legacy"` — без пробного `server/discover` (2026-07-28), сервер реализует классический
  `initialize` + newline-delimited JSON-RPC;
- в Code Mode инструменты доступны как `tools.npu_rag.rag_search(...)`, `rag_index`,
  `rag_status`, `rag_read`, `rag_outline`, `rag_related`, `rag_diff`, `rag_doctor`,
  `rag_cleanup`, `rag_stats`;
- конфиг применяется без перезапуска OpenCode; проверка подключения — `opencode mcp list`.

Пример вывода `rag_search` (гибридный режим + реранк):

```text
rag_search "How do I shut down the background daemon cleanly so NPU resources are released?" · 5 result(s) · hybrid BM25+vector RRF (AND+OR) · rerank Qwen3-Reranker-0.6B 16→5 [tok 0.6ms, engine 1369ms, npu 1134ms, host 234ms] · vectors 16/16 Qwen3-Embedding-0.6B · [tok 0.2ms, engine 58.2ms, embed 58.0ms, cosine 0.12ms] · index: ready · 16 files, 16 chunks

1. docs/shutdown.md:1-3  score=0.9999 (rr #1 + rrf #1 + bm25 #1 + vec 0.782 #1) · Graceful daemon termination
   # Graceful daemon termination

   Graceful termination procedure: the background daemon receives a POST /shutdown request, ...
```

При отсутствии движка/векторов заголовок содержит `BM25 lexical (AND)` и причину, например
`vector: model changed: vectors=..., engine=... · vectors 0/10 (backfilling)`.

## Проверка и замеры

Требуется `fastflow` Python (`numpy`, `tokenizers`); скрипты `verify_*` и `bench_*` работают с уже запущенным демоном, а MCP-скрипты (`verify_mcp_hybrid.py`, `verify_mcp_rerank.py`, `bench_mcp_long_chunks.py`) сами запускают и останавливают демон на порту 17653 (он должен быть свободен) во временном `NPU_RAG_HOME`. Команды выполняются из корня репозитория.

```powershell
# демон e5-small (порт 17653): сверка /embed, /search и бенчмарки
Start-Process engine\build\win\Release\npu-encoder.exe `
  -ArgumentList "--model-dir","models\multilingual-e5-small","--no-reranker","--port","17653"
& "$HOME\fastflow\Scripts\python.exe" engine\tools\verify_e5.py --url http://127.0.0.1:17653
& "$HOME\fastflow\Scripts\python.exe" engine\tools\bench_e5_http.py --url http://127.0.0.1:17653 --iters 20
& "$HOME\fastflow\Scripts\python.exe" engine\tools\verify_search.py --url http://127.0.0.1:17653 --vectors 2000 --iters 20
# остановить перед MCP-скриптами (они занимают порт 17653):
Invoke-RestMethod -Method Post http://127.0.0.1:17653/shutdown

# демон Qwen3-Embedding (порт 17654)
Start-Process engine\build\win\Release\npu-encoder.exe `
  -ArgumentList "--model-dir","models\Qwen3-Embedding-0.6B","--no-reranker","--port","17654"
& "$HOME\fastflow\Scripts\python.exe" engine\tools\verify_qwen3.py --url http://127.0.0.1:17654
& "$HOME\fastflow\Scripts\python.exe" engine\tools\bench_qwen3_http.py --url http://127.0.0.1:17654 --iters 20
# остановить перед запуском демона с реранкером на том же порту:
Invoke-RestMethod -Method Post http://127.0.0.1:17654/shutdown

# демон Qwen3-Embedding + Qwen3-Reranker (порт 17654)
Start-Process engine\build\win\Release\npu-encoder.exe `
  -ArgumentList "--model-dir","models\Qwen3-Embedding-0.6B","--reranker-dir","models\Qwen3-Reranker-0.6B","--port","17654"
& "$HOME\fastflow\Scripts\python.exe" engine\tools\verify_reranker.py --url http://127.0.0.1:17654 --iters 5
& "$HOME\fastflow\Scripts\python.exe" engine\tools\bench_rerank_http.py --url http://127.0.0.1:17654 --iters 5 --warmup 2
# после проверок: Invoke-RestMethod -Method Post http://127.0.0.1:17654/shutdown

# сквозная проверка MCP (автостарт/остановка демона на 17653 во временном NPU_RAG_HOME)
& "$HOME\fastflow\Scripts\python.exe" engine\tools\verify_mcp_hybrid.py --model e5-small --iters 5
& "$HOME\fastflow\Scripts\python.exe" engine\tools\verify_mcp_hybrid.py --model qwen3-embedding-0.6b --iters 5
& "$HOME\fastflow\Scripts\python.exe" engine\tools\verify_mcp_rerank.py --iters 5
& "$HOME\fastflow\Scripts\python.exe" engine\tools\bench_mcp_long_chunks.py --model qwen3-embedding-0.6b --chunks 16

# кернел: strict-верификация всех 12 режимов (ones+full) до тайминга + замеры
engine\build\win\Release\unified_bench.exe --preset e5 --kernels-dir engine\build\kernels --iters 30
engine\build\win\Release\unified_bench.exe --preset qwen3 --kernels-dir engine\build\kernels --iters 30
# только верификация без тайминга: --verify-only; один режим: --mode 0..11

# standalone-замер одной формы (после build_kernels.py --kind standalone)
engine\build\win\Release\gemm_bench.exe `
  --xclbin engine\build\kernels\gemm_i8_64x384x1152_64x64x32.xclbin `
  --inst engine\build\kernels\gemm_i8_64x384x1152_64x64x32.bin `
  --m 64 --k 384 --n 1152 --tile 64,64,32 --scale-mode full
```

Основные параметры проверок и замеров (`--help` у каждого скрипта):

| Скрипт | Параметры (по умолчанию) | Что делает |
|---|---|---|
| `verify_e5.py` | `--url` (17653), `--model-dir` (`models\multilingual-e5-small`), `--min-cos` (0.99) | сверка `/embed` e5 с numpy fp32-эталоном (cosine, batch==single, top-1) |
| `verify_qwen3.py` | `--url` (17654), `--model-dir` (`models\Qwen3-Embedding-0.6B`), `--min-cos` (0.95), `--min-batch-cos` (0.99999) | сверка `/embed` Qwen3 с fp32-эталоном |
| `verify_reranker.py` | `--url` (17654), `--reranker-dir` (`models\Qwen3-Reranker-0.6B`), `--max-logit-diff` (2.0), `--min-corr` (0.98), `--min-batch-eps` (1e-5), `--iters` (5) | сверка `/rerank` с fp32-эталоном (logit diff, корреляция, порядок, batch==single, ошибки) |
| `verify_search.py` | `--url` (17653), `--model-dir` (по arch из `/health`), `--vectors` (2000), `--iters` (20), `--k` (10) | сверка `/search` с numpy cosine на fp16-sidecar + ошибки/латентность |
| `verify_mcp_hybrid.py` | `--model` (`e5-small` или `qwen3-embedding-0.6b`, по умолчанию `e5-small`), `--url` (17653), `--iters` (5) | сквозная проверка MCP: старт <2 с, автостарт демона, бэкфилл, RRF, path-фильтр, инкремент |
| `verify_mcp_rerank.py` | `--model` (`qwen3-embedding-0.6b`), `--url` (17653), `--iters` (5) | сквозная проверка MCP + реранкер: shared ctx, RRF→rerank, fallback, замеры |
| `bench_e5_http.py`, `bench_qwen3_http.py` | `--url` (17653 / 17654), `--iters` (20), `--warmup` (3), `--model-dir` | медиана/p90 `/embed` по формам и батчам |
| `bench_rerank_http.py` | `--url` (17654), `--iters` (3), `--warmup` (1) | медиана/p90 `/rerank` (пары 128..512 токенов, до 20×512) |
| `bench_mcp_long_chunks.py` | `--model` (`e5-small`), `--url` (17653), `--chunks` (16) | пропускная способность бэкфилла на 512-токенных чанках |
| `calibrate_qwen3.py` | `--model-dir` (обязателен), `--output`, `--kind` (`auto`\|`embed`\|`rerank`), `--max-tokens` (2048), `--max-len` (256), `--batch-tokens` (512), `--queries` (8), `--alpha` (0.5), `--clamp-ratio` (100) | офлайн SmoothQuant-калибровка на чанках репозитория → `<model-dir>/smoothquant.bin` |
| `unified_bench.exe` | `--preset` (`e5`\|`qwen3`, по умолчанию `e5`), `--kernels-dir` (`engine/build/kernels`), `--mode` (0..11), `--iters` (30), `--warmup` (3), `--seed` (42), `--no-verify`, `--verify-only`, `--no-switch` | strict verify всех/одного режимов (`ones`+`full`) и замеры kernel-only/e2e + switch cost |
| `gemm_bench.exe` | `--xclbin`, `--inst`, `--m`, `--k`, `--n`, `--tile`, `--iters`, `--warmup`, `--seed`, `--scale-mode` (`ones`\|`small`\|`full`), `--no-verify` | verify + замер одной standalone-формы через `npu_xdna_bridge` |

## Тесты

```powershell
cd <repo>
& "$HOME\fastflow\Scripts\python.exe" -m unittest discover -s tests -v
```

201 тест:
- `tests/test_chunker.py` — нормализация/чанкинг, иерархия символов (Python/indentation,
  C/C++/Allman/operator, JS/TS, Rust, Markdown, многострочные сигнатуры/вызовы, списки
  символов через ` | `), границы блоков;
- `tests/test_store_search.py` — индекс/поиск, инкрементальность, path-фильтр, игнор
  каталогов/бинарников, live-reindex modify/delete, парсинг/timeout `git status`, LRU-кэш
  реранкера и prune;
- `tests/test_vectors.py` — sidecar `vectors.bin` (формат/валидация/roundtrip);
- `tests/test_embeddings.py` — `EmbeddingService` с fake engine/tokenizer (бэкфилл,
  sidecar+meta, RRF, path-фильтр, смена модели → re-embed, прунинг, лексический fallback и
  восстановление, упаковка реранка, prefetch кэша, `for_workspace()`/`vector_identity()`);
- `tests/test_rerank.py` — реранк-сервис и поиск (`RerankServiceTests`, `SearchRerankTests`:
  сортировка по score, fallback на RRF/BM25, ошибки, path-фильтр, шаблон/усечение реранкера,
  head+tail обрезка длинных документов и bucket-хвоста, разделение
  `MODEL_SPECS`/`RERANKER_SPECS`, флаги запуска демона);
- `tests/test_multi_workspace.py` — namespaced RRF, лексический merge, path-фильтр и notes,
  path с префиксом workspace-метки (включая `\` и голую метку) для BM25/векторов,
  общий RRF+один реранк, preflight model/version mismatch, MCP `extra_workspaces`
  (дубликаты/текущий/нет индекса/лимит/валидация);
- `tests/test_smoothquant.py` — формат `smoothquant.bin` (magic/header/размер/порядок
  BF16-векторов) и roundtrip BF16 (пропускается без numpy);
- `tests/test_mcp_smoke.py` — smoke MCP-процесса over stdio (initialize → tools/list →
  rag_status/rag_index/rag_search → rag_read/rag_outline/rag_related/rag_diff → не-ASCII на
  cp1251-консоли → ошибки инструментов, включая валидацию `extra_workspaces`; с
  `NPU_RAG_EMBED=0`, чтобы не поднимать реальный демон);
- `tests/test_search_params.py` — параметры `rag_search`: `mode` (lexical/semantic/hybrid,
  fallback semantic→BM25), `glob`, `max_chars`, `min_score` (валидация и отсечка);
- `tests/test_diversity.py` — diversity-кап `DIVERSITY_MAX_PER_FILE`: unit (жадный перенос
  излишка в хвост, ничего не теряется) и интеграционный (cap=0 vs cap=3 через monkeypatch);
- `tests/test_read.py` — `rag_read`: полный файл, диапазон строк, обрезка за EOF, пустой файл,
  отказ вне workspace (containment), бинарники, лимит размера на выбранный диапазон (чтение
  части большого файла через `start`/`end`);
- `tests/test_navigation.py` — `rag_outline` (символы/диапазоны, Markdown-цепочка, каталог/glob,
  лимиты, пропуск бинарников), `rag_related` (соседи/похожие чанки, fallback строки вне файла,
  неиндексированный файл, валидация) и `rag_diff` (git worktree и `git diff` от `base`,
  расхождение диска с индексом, поиск только по изменённым файлам);
- `tests/test_npuignore.py` — `IgnoreRules` (gitignore-синтаксис: `*`/`**`/`?`, `/`-якорь,
  каталоги, `!`-исключения, reload при изменении/удалении) и исключение из индексации +
  удаление игнорируемых файлов из индекса при live-reindex;
- `tests/test_doctor.py` — `rag_doctor`: чек-лист OK/WARN/FAIL (workspace, индекс, модель,
  embeddings, engine.log), вердикт-заголовок со счётчиками;
- `tests/test_cleanup.py` — `rag_cleanup`: dry-run ничего не удаляет, `confirm=true` удаляет
  только осиротевшие индексы, текущий workspace никогда не удаляется;
- `tests/test_usage.py` — учёт вызовов MCP в `mcp_usage.jsonl`, агрегация по workspace и
  инструментам, диапазон baseline (top-1 … все уникальные файлы), дедупликация файлов,
  `legacy_records` и формат отчёта `rag_stats`;
- `tests/test_monitor.py` — non-GUI логика монитора (`tools/monitor_core.py`): история и
  алерты, оценка экономии токенов, осиротевшие индексы, сводка `rag_doctor` (без tkinter).

## Проверено на репозитории `npu`

- Полная индексация: 129 файлов, 658 чанков, ~0.27 с (без `third_party`/`build`).
- Запросы: 0.3–1.0 мс; находит `docs/architecture.md`, `xdna_bridge.cpp`, `PLAN.md` по
  идентификаторам и русским запросам.

## Ограничения и что дальше

- Реранкер `Qwen3-Reranker-0.6B` включён по умолчанию (если есть каталог модели) и добавляет
  к запросу ~1.4–1.5 с (MCP roundtrip на замерах этапа 2.6; worst case 20 пар × 512 токенов —
  ~3.98 с после этапа 2.9: NPU ~3.96 с, host скрыт под NPU; в 2.6 было 5.3 с, в 2.5 ~6.5 с).
  Для ускорения: `NPU_RAG_RERANK=0` (только RRF), `NPU_RAG_RERANK_TOP` меньше 20 или
  `NPU_RAG_RERANK_MAX_TOKENS=256` (20×256 ≈ 1.85 с после 2.9). При отсутствии каталога/ошибке
  реранкера поиск не ломается — выдача RRF с `rerank unavailable: …` в заголовке.
- Основной режим — один workspace на процесс MCP; другие уже проиндексированные workspace
  подключаются только явно через `rag_search.extra_workspaces` (до 8; live-reindex для них
  не запускается, временные `Store`/query-only сервисы закрываются после поиска). Демон один
  на машину и обслуживает одну модель эмбеддингов (по умолчанию Qwen3-Embedding-0.6B) и один
  реранкер; extra-workspace с другой моделью/dim/версией sidecar отсекается preflight-проверкой
  и участвует только в BM25 (`note:`), а разные основные workspace с разными
  `NPU_RAG_EMBED_MODEL` будут переключать модель и переэмбеддивать sidecar. `e5-small` +
  реранкер занимает 2 `hw_context`, Qwen3 + реранкер — 1.
- Host-часть (`attention/нормы/эпилоги`) по-прежнему считается на CPU (fp32 + AVX2,
  постоянный `ThreadPool`, `NPU_RAG_THREADS`); после оптимизаций 2.5 и 2.6 long-doc 403
  токена — host ~102 мс / total ~315 мс (было 981/1206 мс), батч 12 mixed — host ~74 мс
  (было 547 мс). С этапа 2.9 multi-group `/rerank` перекрывает host с NPU (20×512: `host_ms`
  ≈ 0, total ≈ npu ≈ 3.96 с; одиночная 1×512 — total ≈ 272 мс, host ~73 мс), attention
  остаётся крупнейшей host-фазой (~0.83 с на 20×512), но скрыта под NPU. Профилирование —
  `NPU_RAG_PROFILE=1`.
- Точность Qwen3 ограничена int8-квантизацией активаций per-row (веса per-channel почти не
  теряют). Без калибровки: embedding cosine 0.968, top-1 совпадает; reranker max |Δlogit|
  1.05, корреляция 0.9975, порядок пар и top-1 совпали. С SmoothQuant (этап 2.18,
  `smoothquant.bin` в каталоге модели): embedding min cosine 0.992 (top-1 4/4), reranker
  max |Δlogit| 0.87, корреляция 0.9987, порядок пар и top-1 совпали. Файл необязателен:
  без него движок работает в прежнем режиме; при замене весов модели калибровку нужно
  перегенерировать (`calibrate_qwen3.py`).
- Длина последовательности ограничена 512 токенами (`max_pos=512`, M-варианты 64/256/512)
  для обеих моделей и реранкера; модель Qwen3 поддерживает 32k, но для этого понадобятся
  дополнительные M-варианты/чанкинг. Длинные пары реранкера усекаются до
  `NPU_RAG_RERANK_MAX_TOKENS` (по умолчанию 512: 39 префикс + ≤464 тела + 9 суффикс).
