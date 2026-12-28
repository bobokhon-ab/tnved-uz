from datetime import datetime
from time import time
from typing import Any, Dict, List, Union

from configs import log_to_csv
from llm.graph.graph_builder import graph
from llm.graph.schemas import user_states


async def run_graph(
    user_id: int,
    user_input: Union[str, List[str]],
    username: str = "",
    full_name: str = "",
    is_excel: bool = False,
) -> Union[str, Dict[str, Dict[str, Any]]]:
    start_time = time()

    if isinstance(user_input, str):
        # Обычный запрос
        init_state = {
            "original_query": user_input,
            "response": None,
            "user_id": user_id,
            "username": username,
            "full_name": full_name,
            "is_excel": is_excel,
        }
        result = await graph.ainvoke(init_state)
        output = result["response"]
        user_states[user_id] = result

        # ------- Logging --------
        log_data = {
            "telegram_id": user_id,
            "username": "@" + username,
            "full_name": full_name,
            "query": user_input,
            "codes": ", ".join(result.get("permitted_codes", [])),
            "response": output,
            "timestamp": datetime.now().isoformat(),
            "cost": result.get("total_cost_per_query", 0),
        }
        await log_to_csv(log_data)
        end_time = time()
        print(f"⏳ Time taken: {round((end_time - start_time), 2)}s\n")
        return output

    else:
        # Excel-режим, список описаний
        outputs = {}
        for query in user_input:
            init_state = {
                "original_query": query,
                "response": None,
                "user_id": user_id,
                "username": username,
                "full_name": full_name,
                "is_excel": True,
            }
            result = await graph.ainvoke(init_state)

            outputs[query] = {
                "codes": result.get("codes_for_excel", []),
                "improved_query": result.get("improved_query", ""),
            }
        return outputs
