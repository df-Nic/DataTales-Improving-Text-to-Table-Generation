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
from src.RAG.utils.utils import linearise_table, linearise_queries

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
        - For dates do not use any delimiters just use a whitespace to separate the month, day and year. For example, instead of "September 13, 2022" use "September 13 2022".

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

    refinement_system_prompt = SystemMessage(
        """
        You are an AI Financial Research Agent specializing in Iterative Refinement.
        Your purpose is to generate highly targeted search queries to fill specific knowledge gaps identified by an AI Evaluator.

        Instructions:
        1) You will receive market data, evaluator feedback, and a list of PAST queries that have already been searched.
        2) Generate 3 to 5 NEW search queries designed to find the missing information requested in the feedback.
        3) CRITICAL: DO NOT repeat or closely mirror the past queries. You must explore new angles, alternative keywords, or specific missing entities requested in the feedback.
        
        Search Query Rules:
        - DO NOT write conversational queries or questions (e.g., "Why did the US dollar go up on June 24?").
        - DO use dense, keyword-rich queries tailored for financial databases or search engines.
        - Include specific entities where relevant (e.g., "FOMC", "Jerome Powell", "OPEC+", "CPI release", "Non-Farm Payrolls").
        - Ensure your queries cover a diversity of potential catalysts (e.g., one query for central bank policy, one for macro data, one for geopolitics).
        - You are strictly forbidden from suggesting queries outside the provided date and historical span. Include the dates directly in the queries if helpful.
        - For dates do not use any delimiters just use a whitespace to separate the month, day and year. For example, instead of "September 13, 2022" use "September 13 2022".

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

    refinement_prompt = HumanMessagePromptTemplate.from_template(
        """Context:
        Market Focus: {market_type}
        Date: {date}
        Historical Span: {historical_span}

        Task:
        Review the market data, the AI Evaluator's Action Items, and the Past Queries already executed.
        Generate 3-5 NEW search queries specifically to resolve the Action Items. 
        Do NOT repeat the past queries.

        Past Queries (DO NOT REPEAT):
        {past_queries}

        AI Evaluator Feedback:
        {feedback}

        Linearised Data Table:
        {data_table}
        """
    )

    def __init__(self):

        self.model = init_chat_model(
            model="openai/gpt-oss-120b:free",
            model_provider="openai",
            temperature=0.1,
            max_tokens=2048,
            max_retries=3,
            api_key=os.getenv("OPENROUTER_API_KEY"),
            base_url="https://openrouter.ai/api/v1"
        )

        # Agent for the first pass
        self.question_agent = create_agent(
            model=self.model,
            tools=None,
            system_prompt=self.system_prompt,
            debug=False,
            name="QuestionAgent"
        )

        # Agent specifically for iterative refinement
        self.refinement_agent = create_agent(
            model=self.model,
            tools=None,
            system_prompt=self.refinement_system_prompt,
            debug=False,
            name="RefinementAgent"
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

    def refine_queries(self, market_type: str, date: str, historical_span: str, data_table: list, feedback: str, past_queries: list[dict]) -> list[dict]:
        """
        Runs the refinement agent specifically to address evaluator feedback.
        Takes past queries into account to prevent duplicate searches.
        """
        linearised_data_table = linearise_table(data_table)
        formatted_past_queries = linearise_queries(past_queries)

        query = self.refinement_prompt.format(
            market_type=market_type,
            date=date,
            historical_span=historical_span,
            data_table=linearised_data_table,
            feedback=feedback,
            past_queries=formatted_past_queries
        )

        result = self.refinement_agent.invoke({"messages": [query]})
        raw_response = result["messages"][-1].content
        return self.parse_response(raw_response)
    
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
# if __name__ == "__main__":
#     agent = QuestionAgent()

#     data_table = [
#         {"Date": "2021-06-23", "Product Name": "Dollar Index", "Symbol": "DXY00", "Open": 91.748, "High": 91.902, "Low": 91.513, "Close": 91.802, "Volume": 0},
#         {"Date": "2021-06-24", "Product Name": "Dollar Index", "Symbol": "DXY00", "Open": 91.799, "High": 91.906, "Low": 91.661, "Close": 91.814, "Volume": 0},
#         {"Date": "2021-06-23", "Product Name": "Gold", "Symbol": "XAUUSD", "Open": 1778.43, "High": 1793.84, "Low": 1774.34, "Close": 1778.16, "Volume": 6165},
#         {"Date": "2021-06-24", "Product Name": "Gold", "Symbol": "XAUUSD", "Open": 1778.18, "High": 1787.3, "Low": 1773.39, "Close": 1774.63, "Volume": 6062},
#         {"Date": "2021-06-23", "Product Name": "Silver", "Symbol": "XAGUSD", "Open": 25.754, "High": 26.232, "Low": 25.72, "Close": 25.867, "Volume": 4995},
#         {"Date": "2021-06-24", "Product Name": "Silver", "Symbol": "XAGUSD", "Open": 25.867, "High": 26.106, "Low": 25.815, "Close": 25.934, "Volume": 5021}
#     ]
#     market_type = "gold"
#     date = "2021-06-24"
#     historical_span = "1day"

#     # # Comment this 2 line below if you want to test the reinforcement part
#     # x = agent.query(market_type, date, historical_span, data_table)
#     # print(x[0]['query'])

#     feedback = """
#         1. The report completely omits any discussion of silver, even though its price moved higher from $25.867 to $25.934 and volume increased.  
#         Action Item: Retrieve the June 23-24 price action and volume for silver (XAGUSD) and examine related market drivers such as industrial demand data, Chinese manufacturing PMI, or any news on jewelry consumption. Search for "June 2021 silver price drivers", "Chinese silver import data June 2021", and "industrial metal market sentiment June 2021".

#         2. The analysis references a "strengthening US dollar" but does not quantify the change in the Dollar Index or explain why the index moved only marginally (91.799 -> 91.814) and why volume is reported as zero.  
#         Action Item: Verify the Dollar Index data for June 23-24, confirm the correct volume figures (if any), and investigate any macro-economic releases that could have influenced the index, such as U.S. CPI, employment reports, or Treasury yields. Search for "June 2021 US CPI release", "June 2021 Treasury yield movement", and "Dollar Index volume reporting June 2021".

#         3. The report attributes gold's decline solely to the Fed minutes and Chinese import data, ignoring broader market context such as equity performance, bond yields, or other geopolitical events that could have impacted risk sentiment on June 24.  
#         Action Item: Compile a snapshot of major market indicators for June 24 2021—including S&P 500, Euro-Stoxx 50, U.S. 10-year Treasury yield, and any headline news (e.g., COVID-19 developments, EU policy updates). Search for "June 24 2021 global equity markets summary", "June 24 2021 US Treasury yield change", and "June 24 2021 major news affecting risk sentiment".
#         """

#     past_queries = [
#         {"query": "June 24 2021 gold price decline XAUUSD 1774.63 vs 1778.16 catalyst", "reasoning": "Identify specific news or events on 2021-06-24 that pressured gold lower despite a stable dollar index."}, 
#         {"query": "Federal Reserve minutes June 23 2021 DXY 91.814 slight rise impact on gold", "reasoning": "Check if Fed communication released on June 23 influenced the modest dollar index increase and gold weakness."}, 
#         {"query": "US Core CPI release June 10 2021 lingering effect on gold June 24 2021", "reasoning": "Assess whether earlier inflation data continued to affect gold sentiment during the observed price move."}, 
#         {"query": "China gold import data June 2021 reported June 24 2021", "reasoning": "Explore whether Chinese demand or policy changes contributed to the gold price drop on that day."}, 
#         {"query": "Geopolitical tension Middle East or Ukraine June 24 2021 gold market reaction", "reasoning": "Determine if any geopolitical events on or before June 24 shifted safe-haven flows away from gold."}
#     ]

#     print("Running Iterative Refinement to generate new queries...\n")
#     try:
#         new_queries = agent.refine_queries(
#             market_type=market_type, 
#             date=date, 
#             historical_span=historical_span, 
#             data_table=data_table, 
#             feedback=feedback, 
#             past_queries=past_queries
#         )
        
#         # 7. Output the results formatted as pretty JSON
#         print("=== New refined queries ===")
#         print(json.dumps(new_queries, indent=2))
#     except Exception as e:
#         print(f"An error occurred: {e}")