from typing import NotRequired

from langgraph.graph import MessagesState
from ticket_agent.schemas import AgentResult


class AgentState(MessagesState):
    result: NotRequired[AgentResult]