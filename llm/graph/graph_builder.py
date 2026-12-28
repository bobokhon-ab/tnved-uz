from langgraph.graph import END, StateGraph

from llm.graph.schemas import TNVEDState
from llm.nodes.node1_expand_and_search import expand_and_search
from llm.nodes.node2_analyze_notes_with_llm import analyze_notes_with_llm
from llm.nodes.node3_analyze_explanations_with_llm import analyze_explanations_with_llm
from llm.nodes.node4_final_filter import final_filter
from llm.nodes.node5_final_qdrant_search import final_qdrant_search

graph = (
    StateGraph(TNVEDState)
    .add_node("expand_and_search", expand_and_search)
    .add_node("analyze_notes", analyze_notes_with_llm)
    .add_node("analyze_explanations", analyze_explanations_with_llm)
    .add_node("final_filter", final_filter)
    .add_node("final_search", final_qdrant_search)
    .set_entry_point("expand_and_search")
    .add_conditional_edges(
        "expand_and_search",
        lambda state: END if state.get("invalid_query") else "analyze_notes",
        {END: END, "analyze_notes": "analyze_notes"},
    )
    .add_edge("analyze_notes", "analyze_explanations")
    .add_edge("analyze_explanations", "final_filter")
    .add_edge("final_filter", "final_search")
    .add_edge("final_search", END)
    .compile()
)
