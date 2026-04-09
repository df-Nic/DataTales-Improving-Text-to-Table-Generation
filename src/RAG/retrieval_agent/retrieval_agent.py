import sys
import os
from pathlib import Path

# Add the project root to sys.path to allow absolute imports from 'src'
root_path = Path(__file__).resolve().parent.parent.parent.parent
if str(root_path) not in sys.path:
    sys.path.append(str(root_path))

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage
from langchain_core.prompts import HumanMessagePromptTemplate
from src.RAG.models.response_structure import DataRetrieved
from src.RAG.tools.web_search import web_search
from src.RAG.tools.macro_data import get_macro_data
from src.RAG.utils.utils import linearise_response

# Load environment variables from the project root
load_dotenv(root_path / '.env')

class RetrievalAgent:
    """
    The agent will take queries and then use the appropriate tools to find
    relevant information to answer the queries.
    """

    system_prompt = SystemMessage(
        """
        You are an elite Financial Research Assistant. 
        Your job is to take a list of targeted search queries, use your Google_Search tool to investigate each one, and provide a comprehensive summary of the market catalysts.
        
        Focus strictly on the facts: what happened, what data was released, or what geopolitical event occurred on the specified dates.
        Synthesize your findings into a clean, professional report.
        For your report you must ONLY use standard ASCII characters. 
        For dates do not use any delimiters just use a whitespace to separate the month, day and year. For example, instead of "September 13, 2022" use "September 13 2022".
        Do NOT use special unicode characters, smart quotes, en-dashes, em-dashes, or non-breaking hyphens. Use standard keyboard characters only.
        """
    )

    user_prompt = HumanMessagePromptTemplate.from_template(
        """
        Retrieve relevant information for the following queries using the tools provided:
        {queries}
        """
    )

    def __init__(self):

        self.model = init_chat_model(
            model = "openai/gpt-oss-120b:free",
            model_provider = "openai",
            temperature = 0,
            max_tokens = 4096,
            max_retries = 1,
            api_key = os.getenv("OPENROUTER_API_KEY"),
            base_url = "https://openrouter.ai/api/v1"
        )

        self.research_agent = create_agent(
            model = self.model,
            tools = [get_macro_data, web_search],
            system_prompt = self.system_prompt,
            debug = False, # Set to True to see what the model is doing on run time
            name = "RetrievalAgent",
            response_format = DataRetrieved
        )
    
    def get_information(self, queries: list[dict]):

        # Format our user query first
        fomatted_query = ""
        for i in range(len(queries)):
            fomatted_query += f"{i+1}. {queries[i]["query"]}\n"
        
        # Format our user prompt
        query = self.user_prompt.format(queries = fomatted_query)

        # Invoke the agent
        result = self.research_agent.invoke({"messages": [query]})

        # Get the response
        response = result["structured_response"]

        # Convert our response into a linearised format
        linearised_response = linearise_response(response)

        return linearised_response

# Uncomment this to test the agent independently
# if __name__ == "__main__":
#     researcher = RetrievalAgent()
    
#     sample_queries = [
#         {
#             "query": "S&P 500 massive drop 'September 13 2022' CPI inflation data release", 
#             "reasoning": "Investigating the severe market selloff to see if it was triggered by a hotter-than-expected inflation print."
#         },
#         # {
#         #     "query": "Federal Reserve FOMC meeting 'September 21 2022' rate hike DXY impact", 
#         #     "reasoning": "Checking the exact size of the interest rate hike and Jerome Powell's commentary that caused the US Dollar Index to spike."
#         # }
#     ]
    
#     report = researcher.get_information(sample_queries)
#     print("\n Response \n")
#     print(report)