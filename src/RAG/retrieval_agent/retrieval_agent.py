from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage
from langchain_core.prompts import HumanMessagePromptTemplate
import os
from pydantic import BaseModel, Field
from pathlib import Path
from src.RAG.web_search import web_search

# Get the path to the .env file
env_path = Path(__file__).resolve().parent.parent.parent / '.env'
# Load in our enviornment file containing all the keys
load_dotenv(env_path)

# Structure our agents response
# This is for the individual query findings
class QueryFindings(BaseModel):
    query: str = Field(
        description = "The exact search query that was investigated."
    )
    primary_findings: str = Field(
        description = "A detailed summary of the main discoveries. This must be based strictly and solely on the data retrieved using your tools."
    )
    key_events: list[str] = Field(
        description = "A chronological list of the specific events, data releases, or actions that led to the primary findings."
    )
    key_entities: list[str] = Field(
        description = "Named Entity Recognition (NER): A list of key entities involved, such as specific people (e.g., 'Jerome Powell'), organizations ('OPEC', 'Federal Reserve'), or economic metrics ('CPI', 'DXY')."
    )

# This is for the final output of the agent
class DataRetrieved(BaseModel):
    detailed_findings: list[QueryFindings] = Field(
        description = "A list containing the specific research findings for each query investigated."
    )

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
            model = "nvidia/nemotron-3-super-120b-a12b:free",
            model_provider = "openrouter",
            temperature = 0,
            max_tokens = 4096,
            max_retries = 1,
            api_key = os.getenv("OPENROUTER_API_KEY"),
            base_url = os.getenv("OPENROUTER_BASE_URL")
        )

        self.research_agent = create_agent(
            model = self.model,
            tools = [web_search],
            system_prompt = self.system_prompt,
            debug = False, # Set to True to see what the model is doing on run time
            name = "RetrievalAgent",
            response_format = DataRetrieved
        )
    
    def get_information(self, query: list[dict]):

        # Format our user query first
        fomatted_query = ""
        for i in range(len(query)):
            fomatted_query += f"{i+1}. {query[i]["query"]}\n"
        
        # Format our user prompt
        query = self.user_prompt.format(queries = fomatted_query)

        # Invoke the agent
        result = self.research_agent.invoke({"messages": [query]})

        # Get the response
        raw_response = result["messages"][-1].content

        return raw_response


# Uncomment this to test the agent independently
# if __name__ == "__main__":
#     researcher = RetrievalAgent()
    
#     sample_queries = [
#         {
#             "query": "FOMC meeting minutes 'June 2021' inflation forecast DXY impact", 
#             "reasoning": "Looking for specific Federal Reserve hawkish shifts that caused the Dollar Index to spike."
#         }
#     ]
    
#     report = researcher.get_information(sample_queries)
#     print("\n--- FINDINGS ---\n")
#     print(report)