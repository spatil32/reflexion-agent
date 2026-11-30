# Reflexion Agent (Ollama + LangGraph + Tavily)

A local Reflexion research agent built with **LangGraph**, **LangChain Ollama** (`qwen2.5:7b`), and **Tavily Search**. Based on the Reflexion architecture, the agent generates an initial answer alongside a self-critique and targeted web search queries, executes those searches via `ToolNode`, and iteratively revises its response within a bounded loop.

## Architecture Overview

```mermaid
graph TD
    __start__([__start__]) --> draft
    draft[draft: AnswerQuestion] --> execute_tools[execute_tools: TavilySearch]
    execute_tools --> revise[revise: ReviseAnswer]
    revise -->|iterations < MAX_ITERATIONS| execute_tools
    revise -->|iterations >= MAX_ITERATIONS| __end__([__end__])
```

## Project Structure

```text
reflexion-agent/
├── chains.py         # Prompt templates and ChatOllama structured-output chains (draft & revise)
├── schemas.py        # Pydantic schemas (Reflection, AnswerQuestion, ReviseAnswer)
├── tool_executor.py  # Tavily search batch runner and LangGraph ToolNode setup
├── main.py           # StateGraph orchestration, tool-call adapter nodes, and loop routing
├── README.md         # Project documentation
└── .env              # Environment variables (TAVILY_API_KEY)
```

## Prerequisites

1. **Ollama** installed and running locally, with the `qwen2.5:7b` model pulled:
   ```bash
   ollama pull qwen2.5:7b
   ```
2. **Python 3.11+** with required packages installed:
   ```bash
   pip install python-dotenv pydantic langchain-core langchain-ollama langchain-tavily langgraph
   ```
3. **Environment Configuration** in `.env`:
   ```env
   TAVILY_API_KEY=your_tavily_api_key_here
   ```

## How It Works

1. **`draft` (`chains.py` + `main.py`):**
   - Runs `first_responder` using `ChatOllama(model="qwen2.5:7b", temperature=0)` with `.with_structured_output(AnswerQuestion, method="json_schema")`.
   - Produces an initial ~250-word `answer`, a `reflection` (`missing` and `superfluous` critiques), and 1–3 `search_queries`.
   - `draft_node` adapts the parsed `AnswerQuestion` object into an `AIMessage` containing a `tool_calls` payload so `ToolNode` can process it.
2. **`execute_tools` (`tool_executor.py`):**
   - Uses LangGraph's `ToolNode` with `StructuredTool` wrappers named `AnswerQuestion` and `ReviseAnswer`.
   - Extracts `search_queries` from the latest `AIMessage.tool_calls` and runs them in batch against `TavilySearch(max_results=5)`, appending `ToolMessage` results to `state["messages"]`.
3. **`revise` (`chains.py` + `main.py`):**
   - Runs `revisor` with `.with_structured_output(ReviseAnswer, method="json_schema")` to synthesize Tavily search results, address prior critiques, enforce the 250-word limit, and append numerical citations (`[1]`, `[2]`, etc.).
   - `revise_node` wraps the parsed `ReviseAnswer` object into an `AIMessage` with `tool_calls`.
4. **`event_loop` (`main.py`):**
   - Counts `ToolMessage` entries in `state["messages"]`.
   - Routes back to `execute_tools` while `num_iterations < MAX_ITERATIONS` (`2`), and terminates at `END` once the iteration limit is reached.

## Running the Agent

Execute the graph from the project root:

```bash
python main.py
```

The script prints the Mermaid diagram of the compiled graph, executes the research and revision loop, and outputs the final revised answer.

## Implementation Notes for Local Ollama Models

- **Schema-Constrained Outputs (`method="json_schema"`):** Smaller local models (such as `qwen2.5:7b`) can occasionally emit plain text instead of tool calls when using `.bind_tools()`. Using `.with_structured_output(..., method="json_schema")` enforces Ollama's native JSON-schema constraints for reliable nested Pydantic parsing.
- **`ToolNode` Compatibility Adapter:** Because `.with_structured_output()` returns a Pydantic model directly rather than an `AIMessage` with `.tool_calls`, `_to_tool_ai_message()` in `main.py` wraps each structured output into an `AIMessage(..., tool_calls=[...])` expected by `ToolNode`.
