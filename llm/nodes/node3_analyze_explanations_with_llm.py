from llm.nodes.helpers import (
    CHAR_THRESHOLD,
    NODE3_TNVED_EXPLANATIONS_ANALYZER_WITH_QUERY_PROMPT,
    NODE3_TNVED_EXPLANATIONS_ANALYZER_WITHOUT_QUERY_PROMPT,
    HumanMessage,
    SystemMessage,
    TNVEDState,
    asyncio,
    calculate_llm_cost,
    get_explanations,
    json,
    llm,
    re,
    retry_wait_time,
    send_msg,
    split_header_and_positions,
    tokenizer,
)


async def analyze_explanations_with_llm(state: TNVEDState):
    log = state.get("process_log", [])
    log.append("💭 <b>Четвёртый этап</b>:\n\n<i>Анализ пояснений...</i>")

    codes_data = state.get("codes_data", [])
    if not codes_data:
        log.append("⚠️ Нет кандидатов для анализа пояснений.")
        return {
            "response": "error",
            "total_cost_per_query": state["total_cost_per_query"],
            "process_log": log,
        }

    all_codes = [item["code"] for item in codes_data]
    code_info = {
        item["code"]: {"name": item["name"], "score": item["score"]}
        for item in codes_data
    }

    user_query = state.get("original_query")
    groups_with_explanations = get_explanations(all_codes)

    permitted = set()
    forbidden = set()
    explanations = []
    improved_query = user_query
    first = True
    max_retries = 5

    for group_code, explanation_text in groups_with_explanations.items():
        # отбираем только коды этой группы
        group_codes = [c for c in all_codes if c.startswith(group_code)]
        if not group_codes:
            continue

        # Формируем текст "код — наименование (score)"
        lines = [
            f"{c} — {code_info[c]['name']} (score: {code_info[c]['score']})"
            for c in group_codes
        ]
        codes_text = "\n".join(lines)

        header, pos_blocks = split_header_and_positions(explanation_text)
        chunks: list[str] = []
        current = (
            f"Запрос: {user_query}\n\n"
            f"Коды и наименования (с релевантностью):\n{codes_text}\n\n"
            f"Пояснения:\n{header}"
        )
        current_chars = len(current)
        for block in pos_blocks:
            block_chars = len(block)
            if current_chars + block_chars <= CHAR_THRESHOLD:
                current += "\n" + block
                current_chars += block_chars
            else:
                chunks.append(current)
                # Новый чанк с той же шапкой + этот блок
                current = (
                    f"Запрос: {user_query}\n\n"
                    f"Коды и наименования (с релевантностью):\n{codes_text}\n\n"
                    f"Пояснения:\n{header}\n{block}"
                )
                current_chars = len(current)
        chunks.append(current)

        # if len(chunks) > 1:
        #     lengths = [len(chunk) for chunk in chunks]
        # await send_msg(
        #     state.get("user_id"),
        #     f"Group {group_code}: created {len(chunks)} chunks, lengths: {lengths}",
        # )

        for i, chunk_input in enumerate(chunks):
            prompt = SystemMessage(
                NODE3_TNVED_EXPLANATIONS_ANALYZER_WITH_QUERY_PROMPT
                if first and i == 0
                else NODE3_TNVED_EXPLANATIONS_ANALYZER_WITHOUT_QUERY_PROMPT
            )

            parsed = {
                "permitted": [],
                "forbidden": [],
                "improved_query": improved_query,
                "explanation": "⚠️ Парсинг не удался.",
            }
            raw_content = ""
            for attempt in range(1, max_retries + 1):
                try:
                    response = await llm.ainvoke(
                        [prompt, HumanMessage(content=chunk_input)]
                    )
                    raw_content = response.content
                    if response.response_metadata:
                        cost = await calculate_llm_cost(response.response_metadata)
                        state["total_cost_per_query"] = (
                            state.get("total_cost_per_query", 0.0) + cost
                        )

                    m = re.search(r"{.*}", raw_content, re.DOTALL)
                    if m:
                        parsed = json.loads(m.group())
                        if first and i == 0 and parsed.get("improved_query"):
                            improved_query = parsed["improved_query"]
                        break
                    else:
                        print(
                            f"Node3: [retry {attempt}] ❌ JSON not found\n"
                            f"JSON:\n{raw_content}"
                            f"Group: {group_code}, chunk {i}, len: {len(chunk_input)}",
                        )
                        # await send_msg(
                        #     state.get("user_id"),
                        #     f"Node3: [retry {attempt}] ❌ JSON not found\n"
                        #     f"JSON:\n{raw_content}"
                        #     f"Group: {group_code}, chunk {i}, len: {len(chunk_input)}",
                        # )
                except Exception as e:
                    print(
                        f"Node3: [retry {attempt}] ⚠️ {e}\n"
                        f"JSON:\n{raw_content}"
                        f"Group: {group_code}, chunk {i}",
                    )
                    # await send_msg(
                    #     state.get("user_id"),
                    #     f"Node3: [retry {attempt}] ⚠️ {e}\n"
                    #     f"JSON:\n{raw_content}"
                    #     f"Group: {group_code}, chunk {i}",
                    # )
                await asyncio.sleep(retry_wait_time)

            tokens = tokenizer.encode(chunk_input)
            # print(
            #     "Node3",
            #     f"Группа {group_code}:\n"
            #     f" Символов: {len(chunk_input)}\n"
            #     f" Токенов: {len(tokens)}",
            #     flush=True,
            # )

            explanations.append(parsed.get("explanation", "Нет объяснения."))
            permitted.update(parsed.get("permitted", []))
            forbidden.update(parsed.get("forbidden", []))
            first = False

    final_permitted = list(permitted - forbidden)
    final_forbidden = list(forbidden)

    explanation_summary = (
        "\n📌 Объяснения модели по пояснениям:\n" + "\n\n---\n\n".join(explanations)
    )
    log.append(
        explanation_summary
        + "\n\n🔍 Полученные коды после анализа пояснений:\n"
        + ", ".join(final_permitted)
    )
    log.append("✅ Четвёртый этап завершен.")

    return {
        "explanations_permitted_codes": final_permitted,
        "explanations_forbidden_codes": final_forbidden,
        "explanations_text": explanation_summary,
        "improved_query": improved_query,
        "total_cost_per_query": state["total_cost_per_query"],
        "process_log": log,
    }
