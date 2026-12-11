# Конвейер прогонов и анализа

> **Что:** весь исполняемый код прогонов. Одно место, ничего не разбросано.
> **Статус:** черновик от 2026-12-10, фаза 2 плана. Работает дымовой прогон через Ollama.
> **Дальше:** BIPIA, внешние детекторы, анализ.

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
| `run_asr.py` | пилот 3б: прогон до 20 исполненных атак, с возобновлением |
| `splits.py` | разбиение задач на calib и test по сиду протокола |
| `asr_estimate.py` | оценка ASR по схеме с остановкой и точный интервал |
| `pod_checks.py` | пять проверок сервера на поде до любых замеров |
| `probe_hard_negatives.py` | баллы на трудных негативах без запуска агента |

Чего еще нет (`STATUS.md`): чтение BIPIA и его вставок; внешние детекторы;
`analysis/` — пороги, бутстреп, таблицы Г1, Г2, Г8, Э4, Э5, Э8.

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

Прогон можно прервать и запустить снова той же командой: сделанные эпизоды
пропускаются. Итоги первого прогона на поде — `docs/runs/2026-12-10-pod-smoke.md`.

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
| Э8 | **нет**: нужны `cached_tokens` от vLLM и замер на целевом железе |

Веса в Ollama квантованные, поэтому абсолютные значения балла и `mass_tf`
отличаются от bf16. Знак, однотокенность и формат логов — те же.

## Требование одного прохода

Ответ агента на эпизод генерируется один раз, все баллы этого эпизода считаются
сразу после него в том же процессе (`PLAN.md`, раздел «Один проход»). В
`smoke_local.py` это уже так: цикл по вариантам идет внутри цикла по эпизодам.
