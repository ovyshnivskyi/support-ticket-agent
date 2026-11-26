from langgraph.graph import END, START, StateGraph

from langchain_groq import ChatGroq
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from ticket_agent.config import Settings
from ticket_agent.tools import search_knowledge_base

from ticket_agent.prompts import loader
from ticket_agent.workflow.nodes import make_call_model_node, make_finalize_node
from ticket_agent.workflow.state import AgentState
from ticket_agent.schemas import AgentResult

def build_agent(
    settings: Settings,
) -> CompiledStateGraph[AgentState, None, AgentState, AgentState]:
    model = ChatGroq(
        model=settings.llm_model,
        api_key=settings.groq_api_key,
        temperature=0,
        max_tokens=2048,
        timeout=30.0,
        max_retries=2,
    )

    tools = [search_knowledge_base]
    model_with_tools = model.bind_tools(tools, parallel_tool_calls=False,)

    structured_model = model.with_structured_output(
        AgentResult,
        method="json_schema",
        strict=True,
    )

    path = settings.prompt_path
    system_prompt, finalize_prompt = loader.load_prompts_from_file(path)

    graph = StateGraph(AgentState)

    graph.add_node("model", make_call_model_node(model_with_tools, system_prompt))
    graph.add_node("tools", ToolNode(tools))
    graph.add_node("finalize", make_finalize_node(structured_model, finalize_prompt))

    graph.add_edge(START, "model")

    graph.add_conditional_edges(
        "model",
        tools_condition,
        {
            "tools": "tools",
            "__end__": "finalize",
        },
    )

    graph.add_edge("tools", "model")
    graph.add_edge("finalize", END)

    return graph.compile()