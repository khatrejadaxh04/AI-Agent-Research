from langchain_core.tools import tool
from langchain_community.tools import DuckDuckGoSearchRun, WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper
from datetime import datetime


search = DuckDuckGoSearchRun()

@tool
def search_tool(query: str) -> str:
    """Search the web using DuckDuckGo."""
    return search.run(query)


wiki_api = WikipediaAPIWrapper(top_k_results=1, doc_content_chars_max=500)
wiki = WikipediaQueryRun(api_wrapper=wiki_api)

@tool
def wiki_tool(query: str) -> str:
    """Search Wikipedia for information."""
    return wiki.run(query)


@tool
def save_tool(data: str) -> str:
    """Save structured research to a txt file."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    formatted = f"\n--- Research Output ---\nTimestamp: {timestamp}\n\n{data}\n\n"

    with open("research_output.txt", "a", encoding="utf-8") as f:
        f.write(formatted)

    print("Saved research to research_output.txt")