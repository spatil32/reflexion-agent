from dotenv import load_dotenv
from langchain_core.tools import StructuredTool
from langchain_tavily import TavilySearch
from langgraph.prebuilt import ToolNode

from schemas import AnswerQuestion, ReviseAnswer

load_dotenv()

tavily_tools = TavilySearch(max_results=5)


def run_queries(search_queries: list[str] | None = None, **kwargs):
    """Run the generated queries."""
    queries = search_queries or []
    if not queries:
        return []
    return tavily_tools.batch([{"query": query} for query in queries])


execute_tools = ToolNode(
    [
        StructuredTool.from_function(run_queries, name=AnswerQuestion.__name__),
        StructuredTool.from_function(run_queries, name=ReviseAnswer.__name__),
    ]
)