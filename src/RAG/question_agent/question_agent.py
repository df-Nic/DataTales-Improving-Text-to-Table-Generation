import sys
import os
import json
from pathlib import Path
from dotenv import load_dotenv

# Add the project root to sys.path to resolve 'src' when running as a script
root_path = Path(__file__).resolve().parent.parent.parent.parent
if str(root_path) not in sys.path:
    sys.path.append(str(root_path))

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage
from langchain_core.prompts import HumanMessagePromptTemplate
from src.RAG.utils.utils import linearise_table

# Load environment variables from the project root
load_dotenv(root_path / '.env')

class QuestionAgent:
    """
    A model to figure our what questions or queries we need to
    fetch relevant data for our financial analysis.
    """

    system_prompt = SystemMessage(
        """
        You are an AI Financial Research Agent and Expert Market Analyst.
        Your purpose is to analyze historical market data across various asset classes (equities, commodities, forex, etc.) and generate highly targeted, professional-grade search queries to uncover the real-world catalysts driving the observed price movements.

        Instructions:
        1) You will receive a structured data table containing market pricing for a specific timeframe.
        2) Analyze the table to identify the most significant price actions, trends, or divergences (e.g., an asset dropping sharply, or two normally correlated assets moving in opposite directions).
        3) Generate exactly 5 highly specific search queries designed to find the exact news articles, geopolitical events, earnings reports, or macroeconomic data that caused these movements during the provided dates.

        Search Query Rules:
        - DO NOT write conversational queries or questions (e.g., "Why did the US dollar go up on June 24?").
        - DO use dense, keyword-rich queries tailored for financial databases or search engines.
        - Include specific entities where relevant (e.g., "FOMC", "Jerome Powell", "OPEC+", "CPI release", "Non-Farm Payrolls").
        - Ensure your queries cover a diversity of potential catalysts (e.g., one query for central bank policy, one for macro data, one for geopolitics).
        - You are strictly forbidden from suggesting queries outside the provided date and historical span. Include the dates directly in the queries if helpful.

        You must output your response strictly as a JSON array of objects. Do not include markdown formatting or conversational text outside the JSON.

        Example of GOOD output:
        [
        {"query": "FOMC meeting minutes 'June 2021' inflation forecast DXY impact", "reasoning": "Looking for specific Federal Reserve hawkish shifts that caused the Dollar Index to spike."},
        {"query": "US Core PCE price index release 'June 24 2021' unexpected rise", "reasoning": "Checking if a specific macro inflation data point triggered the broad market selloff."}
        ]

        Example of BAD output (DO NOT DO THIS):
        [
        {"query": "June 24 2021 US dollar index rise cause", "reasoning": "Trying to find out why the dollar went up."}
        ]
        """
    )

    user_prompt = HumanMessagePromptTemplate.from_template(
        """Context:
        Market Focus: {market_type}
        Date: {date}
        Historical Span: {historical_span}

        Task:
        Review the provided market data table below. Based only on the data provided for this exact 
        timeframe, the date is in YYYY-MM-DD format. Identify the major movements and generate 5 targeted search queries to investigate
        what caused them.

        Linearised Data Table:
        {data_table}
        """
    )

    def __init__(self):

        self.model = init_chat_model(
            model = "openai/gpt-oss-120b:free",
            model_provider = "openai",
            temperature = 0.1,
            max_tokens = 2048,
            max_retries = 3,
            api_key = os.getenv("OPENROUTER_API_KEY"),
            base_url = "https://openrouter.ai/api/v1"
        )

        self.question_agent = create_agent(
            model = self.model,
            tools = None,
            system_prompt = self.system_prompt,
            debug = False, # Turn this to true to debug
            name = "QuestionAgent"
        )

    def query(self, market_type: str, date: str, historical_span: str, data_table: list) -> list[dict]:
        """
        Runs the agent against the supplied market snapshot and returns
        5 queries as a list of dicts with 'query' and 'reasoning' keys.
        """

        linearised_data_table = linearise_table(data_table)

        # Format our query with the necessary data
        query = self.user_prompt.format(
            market_type = market_type,
            date = date,
            historical_span = historical_span,
            data_table = linearised_data_table,
        )

        result = self.question_agent.invoke({"messages": [query]})

        # The response will have the query and the response which is the 2nd item/last in the list
        raw_response = result["messages"][-1].content

        cleaned_response = self.parse_response(raw_response)

        return cleaned_response 
    
    def parse_response(self, raw_response: str) -> list[dict]:
        """
        Strips accidental markdown fences and parses the JSON output.
        """
        cleaned = (
            raw_response.strip()
            .removeprefix("```json")
            .removeprefix("```")
            .removesuffix("```")
            .strip()
        )
        try:
            parsed = json.loads(cleaned)
            if not isinstance(parsed, list):
                raise ValueError("Expected a JSON array object.")
            return parsed
        except json.JSONDecodeError as e:
            raise ValueError(f"Agent returned non JSON output")


# Uncomment this to test the agent
if __name__ == "__main__":
    agent = QuestionAgent()

    table = "2021-06-23 | Dollar Index | DXY00 | Open: 91.748 | High: 91.902 | Low: 91.513 | Close: 91.802 | Volume: 0 ; 2021-06-24 | Dollar Index | DXY00 | Open: 91.799 | High: 91.906 | Low: 91.661 | Close: 91.814 | Volume: 0 ; 2021-06-23 | Gold | XAUUSD | Open: 1778.43 | High: 1793.84 | Low: 1774.34 | Close: 1778.16 | Volume: 6165 ; 2021-06-24 | Gold | XAUUSD | Open: 1778.18 | High: 1787.3 | Low: 1773.39 | Close: 1774.63 | Volume: 6062 ; 2021-06-23 | Silver | XAGUSD | Open: 25.754 | High: 26.232 | Low: 25.72 | Close: 25.867 | Volume: 4995 ; 2021-06-24 | Silver | XAGUSD | Open: 25.867 | High: 26.106 | Low: 25.815 | Close: 25.934 | Volume: 5021"
    market_type = "gold"
    date = "2021-06-24"
    historical_span = "1day"

    x = agent.query(market_type, date, historical_span, table)
    print(x[0]['query'])