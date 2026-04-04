import sys
import os
from pathlib import Path

# Add the project root to sys.path to allow absolute imports from 'src'
sys.path.append(str(Path(__file__).resolve().parent.parent.parent.parent))

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage
from langchain_core.prompts import HumanMessagePromptTemplate
from pydantic import BaseModel, Field
from src.RAG.tools.web_search import web_search
from src.RAG.tools.macro_data import get_macro_data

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
    tools_used: list[str] = Field(
        description = "List of tools used to retrieve the information."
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
        For your report you must ONLY use standard ASCII characters. 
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
        response = result["messages"][-1].content

        # Convert our response into a linearised format
        linearised_response = self.linearise_response(response)

        return linearised_response

    def linearise_response(self, response: DataRetrieved) -> str:
        """
        Linearises the response from the retrieval agent.
        """

        linearized_text = "Context:\n\n"
    
        for i, finding in enumerate(response.detailed_findings, 1):
            linearized_text += f"Description: {finding.primary_findings}\n"
            
            # Join lists into clean, comma-separated or numbered strings
            events_str = ", ".join(finding.key_events)
            linearized_text += f"Key Events: {events_str}\n"
            
            entities_str = ", ".join(finding.key_entities)
            linearized_text += f"Key Entities: {entities_str}\n"
        
        return linearized_text

# Uncomment this to test the agent independently
if __name__ == "__main__":
    researcher = RetrievalAgent()
    
    sample_queries = [
        {
            "query": "S&P 500 massive drop 'September 13 2022' CPI inflation data release", 
            "reasoning": "Investigating the severe market selloff to see if it was triggered by a hotter-than-expected inflation print."
        },
        {
            "query": "Federal Reserve FOMC meeting 'September 21 2022' rate hike DXY impact", 
            "reasoning": "Checking the exact size of the interest rate hike and Jerome Powell's commentary that caused the US Dollar Index to spike."
        }
    ]
    
    report = researcher.get_information(sample_queries)
    print("\n--- FINDINGS ---\n")
    print(report)