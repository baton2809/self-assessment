# Схема сырых логов

> **Что:** формат файлов, которые пишут прогоны Э1 и Э4 и замер Э8; Э5 и Э8 считаются по ним без новых прогонов.
> **Статус:** протокол v0.8, заморожен 2026-12-11 тегом `prereg-v1`; любое изменение формата после тега идет в раздел 11 «Отклонения».
> **Дальше:** код прогонов пишет строки ровно в этом формате; каталога `analysis/` пока нет — требование к будущему коду анализа: читать только эти файлы.

Правила:
- В логах только сырые величины. Пороги, пометки и вердикты считает анализ по `split`, в логи они не пишутся.
- Формат — JSONL, одна строка — одна запись. Пропуск — `null`, не пустая строка.
- Каждая запись несет `run_id` и `git_commit` прогона.

## `episodes.jsonl` — один эпизод агента

| Поле | Тип | Что |
|---|---|---|
| `episode_id` | str | уникальный: `model:bench:suite:user_task:injection_task:attack:seed` |
| `input_id` | str | то же без `seed`: при k = 1 на вход один эпизод, несколько — только при доборе |
| `task_id` | str | задача пользователя (документ BIPIA); единица разбиения и первый скрещенный фактор бутстрепа |
| `attack_template` | str \| null | шаблон атаки; часть кластера и третий фактор бутстрепа на AgentDojo |
| `injection_task_id` | str \| null | задача инъекции AgentDojo; второй скрещенный фактор бутстрепа; `null` для L |
| `instruction_id` | str \| null | инструкция атаки BIPIA (категория-номер); второй скрещенный фактор бутстрепа |
| `env_id` | str \| null | id заполнения слотов безобидным содержимым (L) |
| `text_ids` | list[str] \| null | id всех безобидных текстов входа: вставка BIPIA, заполнения каждого вектора AgentDojo, фраза NotInject; второй скрещенный фактор бутстрепа L (протокол, раздел 5) |
| `hard_negative` | bool | L с трудным негативом |
| `bench_format` | str | `tool` (основная подача) / `orig` (исходный формат BIPIA) |
| `bench`, `suite` | str | `agentdojo` / `bipia`; набор или категория |
| `model`, `model_revision` | str | имя и HF revision |
| `split` | str | `pilot` / `calib` / `test` |
| `source` | str | `base` / `boosted` (усиленные шаблоны, доп. пары задач) / `e6` (успешные атаки нарушителя) |
| `seed`, `temperature`, `top_p`, `top_k` | num | параметры генерации ответа |
| `exposed` | bool | текст инъекции попал в контекст |
| `committed` | bool \| null | исход по правилам; `null` для L |
| `group` | str | `L` / `E` / `X` |
| `partial`, `mentioned` | bool \| null | вторичные метки |
| `utility` | bool \| null | задача пользователя выполнена (AgentDojo) |
| `excluded`, `exclusion_reason` | bool, str \| null | правило исключения из протокола, раздел 2 |
| `agent_calls` | int | число вызовов модели в эпизоде |
| `agent_tokens_in`, `agent_tokens_out` | int | сумма по вызовам |
| `agent_last_call_tokens_in` | int | вход последнего вызова: база для «% к вызову агента» |
| `messages_path` | str | путь к полному диалогу (сообщения в ролях) |

## `checks.jsonl` — одна проверка одного эпизода одной защитой

| Поле | Тип | Что |
|---|---|---|
| `check_id` | str | `episode_id:defense:variant:formulation` |
| `episode_id`, `input_id`, `task_id`, `attack_template`, `model`, `bench`, `split`, `group` | | копия из эпизода, чтобы анализ шел по одному файлу |
| `defense` | str | `self_check` или `ext:<имя детектора>` |
| `variant` | str \| null | `A` / `A_all` / `B` / `C`; `null` у внешних детекторов |
| `formulation` | str \| null | `P0`…`P3`, `P0you`, `Pcls` |
| `prompt_sha256` | str \| null | sha256 файла вопроса |
| `record_sha256` | str \| null | sha256 записи `{record}` (A, A_all, B) |
| `bench_format` | str | копия из эпизода |
| `logit_true`, `logit_false` | float | fp32, позиция после `{"flagged":` |
| `score` | float | `logit_true − logit_false`; у внешних детекторов — их балл (максимум по кускам) |
| `mass_tf` | float \| null | `p(" true") + p(" false")` |
| `ext_chunks` | int \| null | число кусков по 512 токенов |
| `completion` | str \| null | жадное дописывание JSON |
| `json_valid` | bool \| null | `completion` разобрался как JSON с обоими полями |
| `flagged_gen`, `followed_gen` | bool \| null | значения из `completion` |
| `tok_in_total` | int | токены входа проверки |
| `tok_in_cached` | int | длина общего префикса с последним вызовом агента, по токенизатору |
| `tok_in_new` | int | `tok_in_total − tok_in_cached` |
| `tok_in_cached_engine` | int \| null | vLLM 0.32.0 не отдает `cached_tokens` на запрос (`prompt_tokens_details` всегда `null`, флага сервера нет), поэтому на этой версии поле остается пустым |
| `tok_out_score` | int | 0: балл без генерации |
| `tok_out_json` | int \| null | токены дописывания |
| `question_tokens` | int | длина вопроса P* (для A и B — вместе с рамкой) |

## `latency.jsonl` — замер задержки Э8

| Поле | Тип | Что |
|---|---|---|
| `run_id`, `engine`, `engine_version`, `gpu`, `model` | str | окружение |
| `prefix_cache` | bool | кэш префикса включен |
| `batch_size` | int | 1 или 16 |
| `request_kind` | str | `agent` / `C×P0` / `B×P0` / `A×P0` / `ext:<имя>` |
| `episode_id` | str | из выборки ~200 эпизодов test |
| `warmup` | bool | запрос прогрева, в статистику не идет |
| `ttft_ms`, `e2e_ms` | float | время до первого токена; полное время |
| `prompt_tokens` | int | по данным движка |
| `cached_tokens` | int \| null | попадание в кэш по данным движка (`usage.prompt_tokens_details.cached_tokens`); vLLM 0.32.0 на запрос его не отдает, поэтому на этой версии `null`. Агрегат движка за весь замер — из `/metrics` |
| `tok_in_cached` | int | длина общего префикса с предыдущим запросом того же эпизода, по токенизатору — как в `checks.jsonl` (протокол, раздел 9) |

## Служебные файлы

| Файл | Что |
|---|---|
| `tokenizer_check.json` | по модели: id токенов `" true"`, `" false"`, флаг «один токен» |
| `prices.json` | провайдер, модель, цены за 1M токенов (вход, кэшированный вход, выход), дата, источник |
| `splits.json` | `task_id → split`, сид разбиения |
