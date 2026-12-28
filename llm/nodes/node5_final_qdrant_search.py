from llm.nodes.helpers import (
    NODE5_ANSWER_WRAPPER_PROMPT,
    NODE5_ANSWER_WRAPPER_WITH_SELF_LEARNED_CODES_PROMPT,
    TNVED_PRODUCTS_COLLECTION,
    FieldCondition,
    Filter,
    HumanMessage,
    MatchValue,
    SystemMessage,
    TNVEDState,
    calculate_llm_cost,
    embeddings,
    llm,
    n_node5,
    qdrant,
    safe_str,
)


async def final_qdrant_search(state: TNVEDState, n: int = n_node5):
    original_query = state.get("original_query")
    search_query = state.get("improved_query") or original_query
    permitted = set(state.get("final_permitted_codes", []))
    forbidden = set(state.get("final_forbidden_codes", [])) - permitted

    query_vector = embeddings.embed_query(search_query)
    try:
        response = await qdrant.query_points(
            collection_name=TNVED_PRODUCTS_COLLECTION,
            query=query_vector,
            limit=n,
            with_payload=True,
            query_filter=Filter(
                must=(
                    [
                        Filter(
                            should=[
                                FieldCondition(
                                    key="prefixes", match=MatchValue(value=p)
                                )
                                for p in permitted
                            ]
                        )
                    ]
                    if permitted
                    else []
                ),
                must_not=[
                    FieldCondition(key="prefixes", match=MatchValue(value=p))
                    for p in forbidden
                ],
            ),
        )
    except Exception as e:
        import traceback

        tb = traceback.format_exc()
        return {
            "response": "❌ Ошибка при поиске в Qdrant:\n" + str(e) + "\n\n" + tb,
            "total_cost_per_query": state["total_cost_per_query"],
            "process_log": state.get("process_log", []),
        }

    code_map: dict[str, dict] = {}
    for point in response.points:
        code = safe_str(point.payload.get("ТН ВЭД"), "Не указано")
        if not code or code in code_map:
            continue
        score = round(point.score, 4)
        code_map[code] = {
            "score": score,
            "text": (
                f"(vector, {score}) — код: {code}, "
                f"наименование: {safe_str(point.payload.get('Наименование продукции'), 'Не указано')}, "
                f"ед.изм.: {safe_str(point.payload.get('Ед. изм.'), '-')}, "
            ),
        }

    # --------- Обработка self learned кодов --------------
    for entry in state.get("self_learn_codes", []):
        code = entry.get("code")
        if not code:
            continue
        code_map.pop(code, None)
        score = round(entry.get("score", 0.0), 4)
        code_map[code] = {
            "score": score,
            "text": (
                f"(самообучение, {score}) — код: {code}, "
                f"наименование: {safe_str(entry.get('name'), 'Не указано')}, "
                f"ед.изм.: {safe_str(entry.get('unit'), '-')}, "
            ),
        }

    # 4) Сортируем и формируем вывод
    sorted_entries = sorted(
        code_map.values(), key=lambda rec: rec["score"], reverse=True
    )
    final_codes = [
        rec["text"].split("— код: ")[1].split(",")[0] for rec in sorted_entries
    ]
    final_text = "\n---\n".join(rec["text"] for rec in sorted_entries)

    # ------------------------ Excel-режим, список описаний ------------------------
    if state.get("is_excel"):
        print(
            f"💲 Общая стоимость запроса: ${state.get('total_cost_per_query', 0.0):.6f}"
        )
        return {
            "response": "Excel is done",
            "codes_for_excel": final_codes,
            "process_log": state.get("process_log", []),
            "total_cost_per_query": state["total_cost_per_query"],
            "improved_query": search_query,
        }

    prompt_text = NODE5_ANSWER_WRAPPER_PROMPT
    if state.get("self_learn_codes"):
        prompt_text += "\n\n" + NODE5_ANSWER_WRAPPER_WITH_SELF_LEARNED_CODES_PROMPT

    response = await llm.ainvoke(
        [
            SystemMessage(prompt_text),
            HumanMessage(
                content=(
                    f"Запрос пользователя: {original_query}\n\n"
                    f"Объяснение:\n{state.get('final_explanation_text', '')}\n\n"
                    f"Результаты:\n{final_text}"
                )
            ),
        ]
    )

    if response.response_metadata:
        cost = await calculate_llm_cost(response.response_metadata)
        state["total_cost_per_query"] = state.get("total_cost_per_query", 0.0) + cost

    log = state.get("process_log", [])
    cost = state.get("total_cost_per_query", 0.0)
    log.append(f"💲 Общая стоимость запроса: ${cost:.6f}")
    print(f"💲 Общая стоимость запроса: ${cost:.6f}")

    return {
        "response": response.content,
        "total_cost_per_query": state["total_cost_per_query"],
        "process_log": log,
    }
