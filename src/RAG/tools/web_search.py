from langchain.tools import tool
from langchain_community.utilities import SerpAPIWrapper
import os

# Tools for our agent to use
# This will be a web search tool for general purpose
@tool
def web_search(query: str) -> str:
    """
    Useful for searching the web for historical financial news, macroeconomic data, 
    and geopolitical events. Input should be a specific search query. 
    Use this ONLY as a last resort to find news, narrative context, or if your primary tools fail.
    """
    search = SerpAPIWrapper(serpapi_api_key=os.getenv("SERPAPI_API_KEY"))
    return search.run(query)