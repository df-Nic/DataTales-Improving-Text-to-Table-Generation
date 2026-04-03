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
    """
    # Initializes the wrapper (automatically grabs SERPAPI_API_KEY from .env)
    search = SerpAPIWrapper(serpapi_api_key=os.getenv("SERPAPI_API_KEY"))
    return search.run(query)