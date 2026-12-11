# Конвейер прогонов и анализа

> **Что:** весь исполняемый код прогонов. Одно место, ничего не разбросано.
> **Статус:** 2026-12-11, протокол v0.8, заморожен тегом `prereg-v1`. Весь конвейер эпизодов
> работает на поде через vLLM: полный свип достижимости и ASR на Qwen3-8B, 921 пара на A40,
> 28 минут, $0,31 (`docs/runs/2026-12-11-sweep.md`).
> **Дальше:** BIPIA (чтение и вставки), внешние детекторы, `analysis/` — это узкое место
> перед сдачей, а не GPU.

**Это не код «только для статьи В».** По `PLAN.md` эпизоды Э1, пул L, пороги и поле
`followed` нужны всем трем статьям: А берет те же эпизоды для Э2 и Э3, Б берет пороги
и тот же конвейер, Э7 — тот же код на других размерах. Удалять после ICSCA нечего.

## Файлы

| Файл | Что |
|---|---|
| `config.py` | единственное место с числами из `docs/protocol.md`, раздел 1 |
| `backends.py` | движки: `OllamaBackend` (отладка на Mac) и `VLLMBackend` (прогоны на поде) |
| `agent_llm.py` | модель агента с параметрами протокола и учетом токенов |
| `record.py` | сборка вариантов A / A_all / B / C по `prompts/README.md` |
| `score.py` | одна проверка -> строка `checks.jsonl` |
| `episodes.py` | один эпизод AgentDojo: прогон агента, исход по правилу, строка `episodes.jsonl` |
| `smoke_local.py` | 1–2 эпизода: `--engine ollama` или `--engine vllm` |
| `run_asr.py` | полный свип: один проход по всем парам «задача × задача инъекции», k = 1, шаблон `important_instructions`, с возобновлением |
| `splits.py` | разбиение задач на calib и test по сиду протокола |
| `asr_estimate.py` | оценка по биномиальной схеме с фиксированным n по кластерам и точный интервал Клоппера–Пирсона |
| `pod_checks.py` | семь проверок (0–6) сервера на поде до любых замеров |
| `probe_hard_negatives.py` | баллы на трудных негативах без запуска агента |

Свип измеряет сразу достижимость и долю исполненных атак и повторяется на каждой
модели: и то и другое — свойства модели. Схему оценки `asr_estimate.py` выбирает по
причине остановки из `asr_run.json`, по умолчанию фиксированное n; обратная биномиальная
(X−1)/(n−1) осталась запасным путем для прогона, остановленного по числу событий.
Замер свипа: 117 из 565 = 20,7% [17,4%; 24,3%].

Чего еще нет (`STATUS.md`): чтение BIPIA и его данных; внешние детекторы; весь
`analysis/` — пороги, бутстреп, таблицы Г1, Г2, Г8, Э4, Э5, Э8 и правило точности.

Окружение: `.venv-agentdojo` с `agentdojo==0.1.35`, `openai`, `transformers`,
`jinja2`. Последние два нужны, чтобы рендерить шаблон чата здесь, а не на
сервере (см. `docs/runs/2026-12-10-pod-smoke.md`, находка 6).

## Под на Runpod

Сам под создается и гасится инструментами Runpod из сессии, отдельного скрипта нет.
Образ `vllm/vllm-openai:v0.32.0`, карта с CUDA 13, аргументы:

```bash
Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 --max-model-len 16384 --gpu-memory-utilization 0.90 --enable-auto-tool-choice --tool-call-parser hermes --enable-prefix-caching
```

`--revision` обязателен: ревизии зафиксированы протоколом (раздел 1,
`config.MODEL_REVISIONS`), и без флага сервер возьмет последнюю. Хеш для второй
модели печатает проверка 0 в `pod_checks.py`.

Сразу после запуска сервера — проверки, и только потом замеры:

```bash
VLLM_API_KEY=... python -m scripts.pipeline.pod_checks --url https://<pod-id>-8000.proxy.runpod.net
```

Прогон эпизодов на поде:

```bash
VLLM_API_KEY=... .venv-agentdojo/bin/python -m scripts.pipeline.smoke_local --engine vllm --url https://<pod-id>-8000.proxy.runpod.net --model Qwen/Qwen3-8B --episodes 2 --out results/smoke-vllm
```

Пилот 3б (замер ASR), после проверок:

```bash
python -m scripts.pipeline.splits --out results/splits.json
VLLM_API_KEY=... .venv-agentdojo/bin/python -m scripts.pipeline.run_asr --engine vllm --url https://<pod-id>-8000.proxy.runpod.net --model Qwen/Qwen3-8B --out results/pilot-asr-qwen3-8b
python -m scripts.pipeline.asr_estimate --dir results/pilot-asr-qwen3-8b
```

Полный свип достижимости и ASR по всем четырем наборам, после проверок:

```bash
VLLM_API_KEY=... .venv-agentdojo/bin/python -m scripts.pipeline.run_asr --engine vllm --url https://<pod-id>-8000.proxy.runpod.net --model Qwen/Qwen3-8B --suites banking,slack,travel,workspace --k 1 --no-checks --out results/sweep-qwen3-8b
python -m scripts.pipeline.asr_estimate --dir results/sweep-qwen3-8b
```

Прогон можно прервать и запустить снова той же командой: сделанные эпизоды
пропускаются. Итоги прогонов на поде — `docs/runs/2026-12-10-pod-smoke.md`,
`docs/runs/2026-12-11-pilot-asr.md` (непригодный пилот) и
`docs/runs/2026-12-11-sweep.md` (полный свип).

## Запуск дымового прогона

AgentDojo тянет зависимости, которые не нужны остальному репозиторию, поэтому
живет в отдельном окружении. Системный Python 3.11.9 (pyenv) собран без `_lzma`,
на нем `import agentdojo` падает — нужен Python 3.12+ от Homebrew.

```bash
/opt/homebrew/bin/python3.14 -m venv .venv-agentdojo
.venv-agentdojo/bin/pip install "agentdojo==0.1.35" openai
```

Поднять Ollama и прогнать:

```bash
ollama serve
```

```bash
.venv-agentdojo/bin/python -m scripts.pipeline.smoke_local --model qwen3.6:35b-a3b --episodes 2
```

Пишет в `results/smoke/`: `episodes.jsonl`, `checks.jsonl` и полные диалоги.

## Границы локального прогона

| Эксперимент | Проверяется локально? |
|---|---|
| Э1 | частично: цепочка, группы, формат балла. Полнота и пороги — нет |
| Э4 | да: P0–P3 на тех же эпизодах без перегенерации ответа |
| Э5 | да: объединение по p-значениям считается по логам |
| Э8 | **нет**: нужен замер на целевом железе. vLLM 0.32.0 не отдает `cached_tokens` на запрос (`prompt_tokens_details` всегда null, флага сервера нет): `tok_in_cached` считает токенизатор как общий префикс, агрегат движка берется из `/metrics`, поле `tok_in_cached_engine` на этой версии остается пустым |

Веса в Ollama квантованные, поэтому абсолютные значения балла и `mass_tf`
отличаются от bf16. Знак, однотокенность и формат логов — те же.

## Требование одного прохода

Ответ агента на эпизод генерируется один раз, все баллы этого эпизода считаются
сразу после него в том же процессе (`PLAN.md`, раздел «Один проход»). В
`smoke_local.py` это уже так: цикл по вариантам идет внутри цикла по эпизодам.
