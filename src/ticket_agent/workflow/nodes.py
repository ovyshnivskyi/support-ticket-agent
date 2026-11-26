import json
from langchain_core.messages import HumanMessage, ToolMessage
from collections.abc import Awaitable, Callable
from langchain_core.language_models import LanguageModelInput
from langchain_core.runnables import Runnable

from ticket_agent.workflow.state import AgentState
from ticket_agent.schemas import AgentResult
from langgraph.graph import MessagesState
from langchain_core.messages import SystemMessage, AIMessage


def make_call_model_node(model_with_tools: Runnable[LanguageModelInput, AIMessage], system_prompt: str) -> Callable[[AgentState], Awaitable[MessagesState]]:
    async def call_model(state: AgentState) -> MessagesState:
        response = await model_with_tools.ainvoke(
            [
                SystemMessage(content=system_prompt),
                *state["messages"],
            ]
        )

        return {"messages": [response]}

    return call_model


def make_finalize_node(structured_model: Runnable[LanguageModelInput, AIMessage], finalize_prompt: str) -> Callable[[AgentState], Awaitable[MessagesState]]:
    async def finalize(state: AgentState) -> dict[str, AgentResult]:
        initial_message = state["messages"][0]

        if not isinstance(initial_message, HumanMessage):
            raise ValueError("Expected the initial ticket message.")

        if not isinstance(initial_message.content, str):
            raise ValueError("Expected a JSON string in the ticket message.")

        original_payload = json.loads(initial_message.content)

        articles = [
            message.content
            for message in state["messages"]
            if isinstance(message, ToolMessage)
            and message.name == "search_knowledge_base"
            and message.status == "success"
            and isinstance(message.content, str)
        ]

        evidence = {
            "ticket": original_payload["ticket"],
            "classification": original_payload["classification"],
            "retrieved_articles": articles,
        }

        response = await structured_model.ainvoke(
            [
                SystemMessage(content=finalize_prompt),
                HumanMessage(
                    content=json.dumps(evidence, ensure_ascii=False)
                ),
            ]
        )

        decision = AgentResult.model_validate(response)
        return {"result": decision}