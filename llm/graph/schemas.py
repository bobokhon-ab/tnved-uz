import operator
from typing import Annotated, Any, Dict, List, Optional, TypedDict


class TNVEDState(TypedDict):
    original_query: Optional[str]
    response: Optional[str]

    # исходные коды и названия (node1)
    codes_data: List[Dict[str, Any]]

    improved_query: Optional[str]
    invalid_query: Optional[bool]

    # node2 (анализ примечаний): свои списки и своё поле с текстом объяснений
    notes_permitted_codes: Optional[list[str]]
    notes_forbidden_codes: Optional[list[str]]
    notes_explanation_text: Optional[str]

    # node3 (анализ пояснений): свои списки и своё поле с текстом объяснений
    explanations_permitted_codes: Optional[list[str]]
    explanations_forbidden_codes: Optional[list[str]]
    explanations_text: Optional[str]

    # node4 (финальный анализ): свои списки и своё поле с текстом объяснений
    final_permitted_codes: Optional[list[str]]
    final_forbidden_codes: Optional[list[str]]
    final_explanation_text: Optional[str]

    user_id: Optional[int]

    process_log: Optional[list[str]]

    self_learn_codes: Optional[list[dict]]

    total_cost_per_query: Optional[float]

    is_excel: Optional[bool]
    codes_for_excel: Optional[list[str]]


user_states: Dict[int, TNVEDState] = {}
