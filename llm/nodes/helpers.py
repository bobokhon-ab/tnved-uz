import asyncio
import json
import re
from collections import Counter, defaultdict
from typing import Dict, Tuple

import pandas as pd
import tiktoken
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue

from bot.notifier import send_msg
from configs import (
    EMBEDDING_MODEL,
    GPT_4O_MINI_INPUT_PRICE_PER_1M,
    GPT_4O_MINI_MODEL,
    GPT_4O_MINI_OUTPUT_PRICE_PER_1M,
    NODE1_QUERY_EXPANDER_IN_EXCEL_PROMPT,
    NODE1_QUERY_EXPANDER_PROMPT,
    NODE2_TNVED_NOTES_ANALYZER_PROMPT,
    NODE3_TNVED_EXPLANATIONS_ANALYZER_WITH_QUERY_PROMPT,
    NODE3_TNVED_EXPLANATIONS_ANALYZER_WITHOUT_QUERY_PROMPT,
    NODE4_FINAL_FILTER_PROMPT,
    NODE5_ANSWER_WRAPPER_PROMPT,
    NODE5_ANSWER_WRAPPER_WITH_SELF_LEARNED_CODES_PROMPT,
    QDRANT_HOST,
    QDRANT_PORT,
    TEMPERATURE,
    TNVED_EXPLANATIONS_TABLE,
    TNVED_NOTES_TABLE,
    TNVED_PRODUCTS_COLLECTION,
    TNVED_SELF_LEARN_PRODUCTS_COLLECTION,
    VECTOR_DIM,
)
from llm.graph.schemas import TNVEDState

n_node1 = 30
n_node5 = 50
n_node1_self_learn = 5
retry_wait_time = 0.1
CHAR_THRESHOLD = 80_000

llm = ChatOpenAI(model=GPT_4O_MINI_MODEL, temperature=TEMPERATURE)
tokenizer = tiktoken.encoding_for_model(GPT_4O_MINI_MODEL)
embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL, dimensions=VECTOR_DIM)
qdrant = AsyncQdrantClient(host=QDRANT_HOST, port=QDRANT_PORT, timeout=30)

tnved_notes_df = pd.read_excel(TNVED_NOTES_TABLE, dtype={"Группа": str})
tnved_explanations_df = pd.read_excel(TNVED_EXPLANATIONS_TABLE, dtype={"Номер": str})


def safe_str(value, fallback):
    return value.strip() if isinstance(value, str) else fallback


async def calculate_llm_cost(response_metadata: dict) -> float:
    """
    Calculates the total cost of a single LLM call based on response_metadata.
    """
    usage = response_metadata.get("token_usage", {})
    input_tokens = int(usage.get("prompt_tokens", 0))
    output_tokens = int(usage.get("completion_tokens", 0))

    input_cost = (input_tokens / 1_000_000) * GPT_4O_MINI_INPUT_PRICE_PER_1M
    output_cost = (output_tokens / 1_000_000) * GPT_4O_MINI_OUTPUT_PRICE_PER_1M
    return round(input_cost + output_cost, 6)


# ===== Кэширование примечаний (notes) по группам =====
def _build_notes_cache(df: pd.DataFrame) -> dict[str, str]:
    cache = {}
    # Сначала собираем все группы
    for grp, subdf in df.groupby("Группа"):
        if pd.isna(grp) or grp == "":
            continue
        grp_str = str(grp).zfill(2)
        # Собираем примечания к разделу и к группе сразу в одну папку
        rows_group = subdf.copy()

        # первая строка subdf уже содержит «Раздел», «Раздел Название», «Группа Название»
        section = rows_group.iloc[0]["Раздел"]
        section_name = rows_group.iloc[0]["Раздел Название"]
        group_name = rows_group.iloc[0]["Группа Название"]

        # Примечания к разделу (все строки, где "Раздел"==section, а "Группа" NaN)
        section_notes = df[(df["Раздел"] == section) & (df["Группа"].isna())]

        notes_lines = [
            f"=== Раздел {safe_str(section, '---')} ===\nНазвание раздела: {safe_str(section_name, '---')}"
        ]
        for _, row in section_notes.iterrows():
            notes_lines.append(
                f"Тип: {safe_str(row.get('Тип примечания'), 'Не указан')}\n"
                f"Текст примечания:\n{safe_str(row.get('Текст примечания'), '---')}\n"
            )

        notes_lines.append(
            f"\n=== Группа {grp_str} ===\nНазвание группы: {safe_str(group_name, '---')}"
        )
        for _, row in rows_group.iterrows():
            notes_lines.append(
                f"Тип: {safe_str(row.get('Тип примечания'), 'Не указан')}\n"
                f"Текст примечания\n{safe_str(row.get('Текст примечания'), '---')}\n"
            )

        cache[grp_str] = "\n".join(notes_lines)

    return cache


NOTES_BY_GROUP = _build_notes_cache(tnved_notes_df)


# ===== Кэширование пояснений (explanations) по группам =====
def _build_explanations_cache(
    df: pd.DataFrame,
) -> Tuple[Dict[str, str], Dict[str, str]]:
    group_cache: Dict[str, str] = {}
    pos_cache: Dict[str, str] = {}

    grp_rows = df[df["Номер"].str.startswith("Группа ", na=False)]
    for _, row in grp_rows.iterrows():
        grp_label = row["Номер"]  # "Группа 28"
        grp = grp_label.split()[-1]  # "28"
        section = row["Раздел"]  # например "III"
        group_name = safe_str(row["name"], "---")
        group_expl = safe_str(row["Пояснения"], "---")

        sec_rows = df[df["Номер"] == section]
        sec_name = (
            safe_str(sec_rows.iloc[0]["name"], "---") if not sec_rows.empty else "---"
        )
        sec_expl = (
            safe_str(sec_rows.iloc[0]["Пояснения"], "---")
            if not sec_rows.empty
            else "---"
        )

        text = (
            f"=== Раздел {section} ===\n"
            f"Название раздела: {sec_name}\n"
            f"Текст пояснения:\n{sec_expl}\n\n"
            f"=== {grp_label} ===\n"
            f"Название группы: {group_name}\n"
            f"Текст пояснения:\n{group_expl}\n"
        )
        group_cache[grp] = text

    pos_rows = df[df["Номер"].str.match(r"^\d{4}$", na=False)]
    for _, row in pos_rows.iterrows():
        pos = row["Номер"]  # например "2827"
        pos_name = safe_str(row["name"], "---")
        pos_expl = safe_str(row["Пояснения"], "---")
        pos_cache[pos] = (
            f"=== Позиция {pos} ===\n"
            f"Название позиции: {pos_name}\n"
            f"Текст пояснения:\n{pos_expl}\n"
        )

    return group_cache, pos_cache


GROUP_EXPL, POS_EXPL = _build_explanations_cache(tnved_explanations_df)


# Теперь get_notes и get_explanations просто вытаскивают строки из кэшей
def get_notes(codes: list[str]) -> dict[str, str]:
    result = {}
    for code in codes:
        grp = code[:2]
        if grp in NOTES_BY_GROUP:
            result[grp] = NOTES_BY_GROUP[grp]
    return result


def get_explanations(codes: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    grp_set = {c[:2] for c in codes}
    pos_set = {c[:4] for c in codes}

    for grp in grp_set:
        grp_text = GROUP_EXPL.get(grp)
        if not grp_text:
            continue

        parts = [grp_text]
        for pos in sorted(pos_set):
            if pos.startswith(grp) and pos in POS_EXPL:
                parts.append(POS_EXPL[pos])

        out[grp] = "\n".join(parts)

    return out


def split_header_and_positions(expl_text: str) -> tuple[str, list[str]]:
    lines = expl_text.splitlines(keepends=True)
    header_lines = []
    pos_blocks = []
    current_block = []
    for line in lines:
        if line.startswith("=== Позиция"):
            if current_block:
                pos_blocks.append("".join(current_block))
            current_block = [line]
        elif current_block:
            current_block.append(line)
        else:
            header_lines.append(line)
    if current_block:
        pos_blocks.append("".join(current_block))
    return "".join(header_lines), pos_blocks
