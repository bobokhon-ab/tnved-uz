from llm.nodes.helpers import (
    NODE2_TNVED_NOTES_ANALYZER_PROMPT,
    HumanMessage,
    SystemMessage,
    TNVEDState,
    asyncio,
    calculate_llm_cost,
    get_notes,
    json,
    llm,
    re,
    retry_wait_time,
    send_msg,
    tokenizer,
)


# noinspection PyTypeChecker
async def analyze_notes_with_llm(state: TNVEDState):
    log = state.get("process_log", [])
    log.append("💭 <b>Третий этап</b>:\n\n<i>Анализ примечаний...</i>")

    # берем исходные коды сразу из node1
    codes_data = state.get("codes_data", [])
    if not codes_data:
        log.append("⚠️ Нет кандидатов для анализа примечаний.")
        return {
            "response": "error",
            "total_cost_per_query": state["total_cost_per_query"],
            "process_log": log,
        }

    code_info = {item["code"]: (item["name"], item["score"]) for item in codes_data}
    all_codes = list(code_info)

    user_query = state.get("original_query")
    group_to_notes = get_notes(all_codes)

    permitted = set()
    forbidden = set()
    explanations = []
    max_retries = 5

    for group_code, notes_text in group_to_notes.items():
        group_codes = [c for c in all_codes if c.startswith(group_code)]
        if not group_codes:
            continue

        lines = []
        for c in group_codes:
            nm, sc = code_info.get(c, ("(наименование отсутствует)", 0.0))
            lines.append(f"{c} — {nm} (score: {sc})")
        codes_text = "\n".join(lines)

        full_input = (
            f"Запрос: {user_query}\n\n"
            f"Коды и наименования (с релевантностью):\n{codes_text}\n\n"
            f"Примечания:\n{notes_text}"
        )

        prompt = SystemMessage(NODE2_TNVED_NOTES_ANALYZER_PROMPT)
        parsed = {
            "permitted": [],
            "forbidden": [],
            "explanation": "⚠️ Ошибка парсинга.",
        }
        raw_content = ""

        for attempt in range(1, max_retries + 1):
            try:
                response = await llm.ainvoke([prompt, HumanMessage(content=full_input)])
                raw_content = response.content
                raw_content = re.sub(r",\s*}", "}", raw_content)
                if response.response_metadata:
                    cost = await calculate_llm_cost(response.response_metadata)
                    state["total_cost_per_query"] = (
                        state.get("total_cost_per_query", 0.0) + cost
                    )

                m = re.search(r"{.*}", raw_content, re.DOTALL)
                if m:
                    parsed = json.loads(m.group())
                    break  # Успешно
                else:
                    print(f"Node2: [retry {attempt}] ❌ JSON pattern not found")
                    print(f"↪️ LLM raw content:\n{raw_content}\n")
                    # await send_msg(
                    #     state.get("user_id"),
                    #     f"Node2: [retry {attempt}] ❌ JSON pattern not found\n\n↪️ LLM raw content:\n{raw_content}\nGroup code: {group_code}\nLength of notes: {len(notes_text)}",
                    # )
            except Exception as e:
                print(f"Node2: [retry {attempt}] ⚠️ JSON parsing error:", e)
                print(f"↪️ LLM raw content:\n{raw_content}\n")
                # await send_msg(
                #     state.get("user_id"),
                #     f"Node2: [retry {attempt}] ❌ JSON pattern not found\n\n↪️ LLM raw content:\n{raw_content}\nGroup code: {group_code}\nLength of notes: {len(notes_text)}",
                # )

            await asyncio.sleep(retry_wait_time)

        explanations.append(parsed.get("explanation", "Нет объяснения."))
        permitted.update(parsed.get("permitted", []))
        forbidden.update(parsed.get("forbidden", []))

        # tokens = tokenizer.encode(notes_text)
        # print(
        #     "Node2",
        #     f"Группа {group_code}:\n"
        #     f" Символов: {len(full_input)}\n"
        #     f" Токенов: {len(tokens)}",
        #     flush=True,
        # )

    # вычитаем «запрещенные» из «разрешенных»
    final_permitted = list(permitted - forbidden)
    final_forbidden = list(forbidden)

    explanation_text = "\n📌 Объяснения модели по примечаниям:\n" + "\n\n---\n\n".join(
        explanations
    )
    msg = explanation_text + "\n\n🔍 Полученные коды:\n" + ", ".join(final_permitted)
    log.append(msg)
    log.append("✅ Третий этап завершен.")

    return {
        "notes_permitted_codes": final_permitted,
        "notes_forbidden_codes": final_forbidden,
        "notes_explanation_text": explanation_text,
        "total_cost_per_query": state["total_cost_per_query"],
        "process_log": log,
    }
