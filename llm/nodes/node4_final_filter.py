from llm.nodes.helpers import (
    NODE4_FINAL_FILTER_PROMPT,
    HumanMessage,
    SystemMessage,
    TNVEDState,
    asyncio,
    calculate_llm_cost,
    json,
    llm,
    re,
    retry_wait_time,
    send_msg,
)


# noinspection PyTypeChecker
async def final_filter(state: TNVEDState):
    log = state.get("process_log", [])
    log.append("💭 <b>Пятый этап начался</b>:\n\n<i>Финальная фильтрация...</i>")

    # Получаем из state все необходимые поля
    user_query = state.get("original_query")
    codes_data = state.get("codes_data", [])

    notes_permitted = set(state.get("notes_permitted_codes", []) or [])
    notes_forbidden = set(state.get("notes_forbidden_codes", []) or [])
    notes_text = state.get("notes_explanation_text", "")

    expl_permitted = set(state.get("explanations_permitted_codes", []) or [])
    expl_forbidden = set(state.get("explanations_forbidden_codes", []) or [])
    expl_text = state.get("explanations_text", "")

    # Собираем единый список всех кандидатов
    if not codes_data:
        msg = "⚠️ Нет кандидатов для финальной фильтрации."
        log.append(msg)
        return {
            "response": msg,
            "total_cost_per_query": state["total_cost_per_query"],
            "process_log": log,
        }

    codes_block = "\n".join(f"{d['code']} — {d['name']}" for d in codes_data)

    # Формируем вход для LLM
    full_input = (
        f"Коды — названия:\n{codes_block}\n\n"
        f"Результаты анализа примечаний:\n"
        f"- Разрешённые коды: {sorted(notes_permitted)}\n"
        f"- Запрещённые коды: {sorted(notes_forbidden)}\n"
        f"Тексты примечаний:\n{notes_text}\n\n"
        f"Результаты анализа пояснений:\n"
        f"- Разрешённые коды: {sorted(expl_permitted)}\n"
        f"- Запрещённые коды: {sorted(expl_forbidden)}\n"
        f"Тексты пояснений:\n{expl_text}"
    )

    prompt = SystemMessage(NODE4_FINAL_FILTER_PROMPT.format(user_query=user_query))
    parsed = {"permitted": [], "forbidden": [], "explanation": "⚠️ Парсинг не удался."}

    max_retries = 5
    raw_content = ""
    for attempt in range(1, max_retries + 1):
        try:
            response = await llm.ainvoke([prompt, HumanMessage(content=full_input)])
            raw_content = response.content
            if response.response_metadata:
                cost = await calculate_llm_cost(response.response_metadata)
                state["total_cost_per_query"] = (
                    state.get("total_cost_per_query", 0.0) + cost
                )

            m = re.search(r"{.*}", raw_content, re.DOTALL)
            if m:
                parsed = json.loads(m.group())
                break
            else:
                print(
                    f"Node4: [retry {attempt}] ❌ JSON pattern not found\n\n↪️ LLM raw content:\n{raw_content}\nLength of expl text: {len(expl_text)}",
                )
                # await send_msg(
                #     state.get("user_id"),
                #     f"Node4: [retry {attempt}] ❌ JSON pattern not found\n\n↪️ LLM raw content:\n{raw_content}\nLength of expl text: {len(expl_text)}",
                # )
        except Exception as e:
            print(
                f"Error: {e}\nNode4: [retry {attempt}] ❌ JSON pattern not found\n\n↪️ LLM raw content:\n{raw_content}\nLength of expl text: {len(expl_text)}"
            )
            # await send_msg(
            #     state.get("user_id"),
            #     f"Node4: [retry {attempt}] ❌ JSON pattern not found\n\n↪️ LLM raw content:\n{raw_content}\nLength of expl text: {len(expl_text)}",
            # )

        await asyncio.sleep(retry_wait_time)

    final_permitted = parsed.get("permitted", [])
    final_forbidden = parsed.get("forbidden", [])
    final_expl = parsed.get("explanation", "")

    explanation_block = "\n📌 Финальные объяснения:\n" + final_expl
    log.append(
        explanation_block
        + "\n\n🔍 Окончательные разрешённые коды:\n"
        + ", ".join(final_permitted)
    )
    log.append("✅ Пятый этап завершён.")

    return {
        "final_permitted_codes": final_permitted,
        "final_forbidden_codes": final_forbidden,
        "final_explanation_text": final_expl,
        "total_cost_per_query": state["total_cost_per_query"],
        "process_log": log,
    }
