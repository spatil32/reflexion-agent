from typing import List

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.graph import END, MessagesState, StateGraph

from chains import first_responder, revisor
from tool_executor import execute_tools

load_dotenv()

MAX_ITERATIONS = 2


def _to_tool_ai_message(parsed: object, tool_name: str, call_id: str) -> AIMessage:
    args = parsed.model_dump() if hasattr(parsed, "model_dump") else dict(parsed)
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": tool_name,
                "args": args,
                "id": call_id,
            }
        ],
    )


def draft_node(state: MessagesState) -> dict:
    parsed = first_responder.invoke({"messages": state["messages"]})
    return {
        "messages": [
            _to_tool_ai_message(
                parsed, tool_name="AnswerQuestion", call_id="call_draft_1"
            )
        ]
    }


def revise_node(state: MessagesState) -> dict:
    parsed = revisor.invoke({"messages": state["messages"]})
    return {
        "messages": [
            _to_tool_ai_message(
                parsed, tool_name="ReviseAnswer", call_id="call_revise_1"
            )
        ]
    }


def event_loop(state: MessagesState) -> str:
    messages: List[BaseMessage] = state["messages"]
    num_iterations = sum(isinstance(item, ToolMessage) for item in messages)
    if num_iterations >= MAX_ITERATIONS:
        return END
    return "execute_tools"


builder = StateGraph(MessagesState)

builder.add_node("draft", draft_node)
builder.add_node("execute_tools", execute_tools)
builder.add_node("revise", revise_node)

builder.add_edge("draft", "execute_tools")
builder.add_edge("execute_tools", "revise")
builder.add_conditional_edges("revise", event_loop, ["execute_tools", END])
builder.set_entry_point("draft")

graph = builder.compile()

print(graph.get_graph().draw_mermaid())

if __name__ == "__main__":
    res = graph.invoke(
        {
            "messages": [
                HumanMessage(
                    content=(
                        "Write about AI-Powered SOC / autonomous soc problem domain,"
                        " list startups that do that and raised capital."
                    )
                )
            ]
        }
    )

    last_ai = next(
        (
            m
            for m in reversed(res["messages"])
            if isinstance(m, AIMessage) and m.tool_calls
        ),
        None,
    )
    if last_ai:
        print(last_ai.tool_calls[0]["args"].get("answer", ""))

    print(res)