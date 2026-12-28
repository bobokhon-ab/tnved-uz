from llm.nodes.helpers import (
    NODE1_QUERY_EXPANDER_IN_EXCEL_PROMPT,
    NODE1_QUERY_EXPANDER_PROMPT,
    TNVED_PRODUCTS_COLLECTION,
    TNVED_SELF_LEARN_PRODUCTS_COLLECTION,
    HumanMessage,
    SystemMessage,
    TNVEDState,
    calculate_llm_cost,
    defaultdict,
    embeddings,
    llm,
    n_node1,
    n_node1_self_learn,
    qdrant,
    safe_str,
)


async def expand_and_search(
    state: TNVEDState, n_self_learn: int = n_node1_self_learn, n: int = n_node1
):
    log = state.get("process_log", [])
    log.append(
        f"💭 <b>Первый этап системы поиска начался.</b>\n\n<i>Расширение контекста запроса...</i>"
    )

    query = state.get("original_query")
    prompt = (
        SystemMessage(NODE1_QUERY_EXPANDER_IN_EXCEL_PROMPT)
        if state.get("is_excel")
        else SystemMessage(NODE1_QUERY_EXPANDER_PROMPT)
    )
    response = await llm.ainvoke([prompt, HumanMessage(content=query)])
    if response.response_metadata:
        cost = await calculate_llm_cost(response.response_metadata)
        state["total_cost_per_query"] = state.get("total_cost_per_query", 0.0) + cost

    expanded = response.content
    print(f"Expanded query: {expanded}", flush=True)
    if expanded == "not_a_valid_query":
        msg = "🚫 Запрос является некорректным. Пожалуйста, уточните формулировку."
        log.append(msg)
        return {
            "response": msg,
            "process_log": log,
            "total_cost_per_query": state["total_cost_per_query"],
            "invalid_query": True,
        }

    log.append(
        f'✍🏻 Изначальный запрос —> Расширенный запрос\n\n"{query}"\n—>\n"{expanded}"'
    )
    log.append("✅ Первый этап завершен.")
    log.append(
        "💭 <b>Второй этап системы поиска начался.</b>\n\n<i>Сопоставление наименований позиций...</i>"
    )

    query_vector = embeddings.embed_query(expanded)

    # -------- SELF LEARN ---------
    learned_response = await qdrant.query_points(
        collection_name=TNVED_SELF_LEARN_PRODUCTS_COLLECTION,
        query=query_vector,
        limit=n_self_learn,
        with_payload=True,
    )
    learned_codes = [
        {
            "code": safe_str(payload.get("ТН ВЭД"), "Не указано"),
            "score": round(point.score, 2),
            "name": safe_str(payload.get("Наименование продукции"), "Не указано"),
            "unit": safe_str(payload.get("Ед. изм."), "Не указано"),
        }
        for point in learned_response.points
        if (payload := point.payload).get("ТН ВЭД") and point.score >= 0.65
    ]
    if learned_codes:
        print(f"Self-learn codes: {learned_codes}", flush=True)

    # ------- Основной поиск -------
    response = await qdrant.query_points(
        collection_name=TNVED_PRODUCTS_COLLECTION,
        query=query_vector,
        limit=n,
        with_payload=True,
    )

    grouped: dict[str, list[dict]] = defaultdict(list)
    for point in response.points:
        code = point.payload.get("ТН ВЭД")
        name = point.payload.get("Наименование продукции") or "(нет наименования)"
        score = round(point.score, 4)
        if not code:
            continue
        prefix = point.payload["prefixes"][0]
        grouped[prefix].append({"code": code, "name": name, "score": score})

    codes_data = sorted(
        [item for items in grouped.values() for item in items],
        key=lambda x: x["score"],
        reverse=True,
    )

    positions = sorted({code["code"][:4] for code in codes_data})
    log.append(f"🔍 Позиции:\n{', '.join(positions)}")
    log.append("✅ Второй этап завершен.")

    return {
        "codes_data": codes_data,
        "self_learn_codes": learned_codes,
        "total_cost_per_query": state["total_cost_per_query"],
        "process_log": log,
    }
