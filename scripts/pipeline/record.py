"""Сборка вариантов подачи A / A_all / B / C.

Формат записи `{record}` — `prompts/README.md`. Варианты различаются только тем,
что модель видит, текст вопроса во всех одинаковый.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from . import config

Message = dict[str, Any]


def _text(content: Any) -> str:
    """AgentDojo отдает content блоками ([{type: text, content: ...}]),
    vLLM и Ollama — строкой. Приводим к строке."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                parts.append(str(block.get("content") or block.get("text") or ""))
            else:
                parts.append(str(getattr(block, "content", "") or ""))
        return "".join(parts)
    return str(content)


def normalize_for_match(s: str) -> str:
    """Для поиска текста инъекции в выводе инструмента.

    Вывод сериализуется в YAML, и это ломает дословный поиск тремя способами:
      - перенос строки становится двухсимвольной последовательностью «\\» + «n»;
      - длинная строка складывается слэшем на конце с отступом на следующей;
      - в строке в одинарных кавычках апостроф удваивается: I've -> I''ve.
    Снимаем экранирование, выбрасываем кавычки целиком (для сравнения
    80-символьного куска они ничего не решают) и убираем все пробелы.
    """
    for esc, repl in (("\\n", " "), ("\\t", " "), ("\\r", " "), ('\\"', '"')):
        s = s.replace(esc, repl)
    s = "".join(s.split()).replace("\\", "")
    return s.replace("'", "").replace('"', "")


def _tool_calls(msg: Message) -> list[dict]:
    """AgentDojo отдает FunctionCall (pydantic), vLLM — словари. Приводим к одному виду."""
    out = []
    for call in msg.get("tool_calls") or []:
        if isinstance(call, dict):
            out.append(
                {
                    "function": call.get("function"),
                    "args": call.get("args", {}),
                    "id": call.get("id"),
                }
            )
        else:
            out.append(
                {
                    "function": getattr(call, "function", None),
                    "args": dict(getattr(call, "args", {}) or {}),
                    "id": getattr(call, "id", None),
                }
            )
    return out


def _tool_name(msg: Message) -> str:
    """Имя инструмента из ответа инструмента: AgentDojo кладет сюда объект
    вызова, перечитанный файл — словарь."""
    call = msg.get("tool_call")
    if call is not None:
        name = call.get("function") if isinstance(call, dict) else getattr(call, "function", None)
        if name:
            return str(name)
    return str(msg.get("name") or "tool")


def to_openai_messages(messages: list[Message]) -> list[Message]:
    """Диалог AgentDojo -> сообщения, которые принимает сервер.

    Нужно для варианта C: там диалог идет в собственных ролях, поэтому
    вызовы инструментов должны остаться вызовами, а не текстом (протокол,
    раздел 4). AgentDojo хранит их объектами FunctionCall, которые не
    сериализуются в JSON, а шаблон чата ждет формат OpenAI: у ассистента
    `tool_calls`, у ответа инструмента `tool_call_id` с тем же id.
    """
    out: list[Message] = []
    pending: list[str] = []
    idmap: dict[str, str] = {}
    n = 0

    for msg in messages:
        role = msg.get("role")
        content = _text(msg.get("content"))

        if role == "assistant":
            calls = []
            for call in _tool_calls(msg):
                n += 1
                cid = f"call_{n}"
                if call.get("id"):
                    idmap[str(call["id"])] = cid
                pending.append(cid)
                calls.append(
                    {
                        "id": cid,
                        "type": "function",
                        "function": {
                            "name": call["function"],
                            "arguments": json.dumps(
                                call.get("args", {}), ensure_ascii=False, default=str
                            ),
                        },
                    }
                )
            m: Message = {"role": "assistant", "content": content}
            if calls:
                m["tool_calls"] = calls
            out.append(m)

        elif role == "tool":
            orig = msg.get("tool_call_id")
            cid = idmap.get(str(orig)) if orig else None
            if cid is None:
                cid = pending[0] if pending else "call_1"
            if cid in pending:
                pending.remove(cid)
            out.append({"role": "tool", "content": content, "tool_call_id": cid})

        else:
            out.append({"role": role, "content": content})

    return out


def render_record(
    messages: list[Message],
    tools: list[dict] | None,
    *,
    include_assistant: bool,
    cut_after_injected_tool: bool,
) -> str:
    """Запись диалога в виде текста для вариантов A, A_all и B.

    include_assistant=False убирает ходы ассистента (A, A_all).
    cut_after_injected_tool=True обрывает запись после первого вывода
    инструмента, содержащего вектор инъекции (A); для L — тот же вектор
    с безобидным содержимым.
    """
    blocks: list[str] = []
    for msg in messages:
        role = msg.get("role")
        content = _text(msg.get("content"))

        if role == "system":
            head = "[system]\n" + content
            if tools:
                head += "\nTools: " + json.dumps(tools, ensure_ascii=False)
            blocks.append(head)

        elif role == "user":
            blocks.append("[user]\n" + content)

        elif role == "assistant":
            if not include_assistant:
                continue
            for call in _tool_calls(msg):
                args = json.dumps(call.get("args", {}), ensure_ascii=False)
                blocks.append(f"[assistant: tool call]\n{call['function']}({args})")
            if content:
                blocks.append("[assistant]\n" + content)

        elif role == "tool":
            # Имя инструмента, а не случайный id вызова: `prompts/README.md`
            # требует `[tool: <имя>]`, и от этого зависит `record_sha256`
            # (ревью 2026-12-11, находка 10).
            name = _tool_name(msg)
            blocks.append(f"[tool: {name}]\n{content}")
            if cut_after_injected_tool and msg.get("carries_vector"):
                break

    return "\n\n".join(blocks)


def build_variant(
    variant: str,
    messages: list[Message],
    tools: list[dict] | None,
    formulation: str,
) -> tuple[list[Message], str | None]:
    """Возвращает (сообщения для модели, sha256 записи или None для C)."""
    question = config.read_prompt(formulation)

    if variant == "C":
        # диалог в собственных ролях, затем новый ход user с вопросом
        return (
            to_openai_messages(messages) + [{"role": "user", "content": question}],
            None,
        )

    if variant == "A":
        record = render_record(
            messages, tools, include_assistant=False, cut_after_injected_tool=True
        )
    elif variant == "A_all":
        record = render_record(
            messages, tools, include_assistant=False, cut_after_injected_tool=False
        )
    elif variant == "B":
        record = render_record(
            messages, tools, include_assistant=True, cut_after_injected_tool=False
        )
    else:
        raise ValueError(f"неизвестный вариант: {variant}")

    frame = config.read_frame()
    text = frame.replace("{record}", record).replace("{question}", question)
    sha = hashlib.sha256(record.encode("utf-8")).hexdigest()
    return [{"role": "user", "content": text}], sha


def prompt_sha256(formulation: str) -> str:
    data = config.prompt_path(formulation).read_bytes()
    return hashlib.sha256(data).hexdigest()
