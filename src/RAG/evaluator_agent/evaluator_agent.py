import os
import sys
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

class EvaluatorAgent:
    """
    Evaluates a generated financial report against the raw data and provides 
    specific feedback on missing catalysts or factual gaps.
    """

    system_prompt = SystemMessage(
        """
        You are an expert Financial Editor and Reviewer.
        Your job is to read a generated financial market report and the original raw market data.
        
        Identify missing information, unverified claims, or major market movements in the raw data that the report failed to explain.
        
        Strict formatting and output rules:
        1. Output plain text only. Do not use any Markdown formatting whatsoever (no asterisks, no bolding, no hashes, no bullet points using special characters). Use standard numbers for lists.
        2. Limit your feedback to exactly the 3 most critical areas for improvement. Prioritize the largest gaps in the report.
        3. For each of the 3 points, provide a detailed 'Action Item'. Explain exactly what the next research assistant should search for, including specific dates, financial entities, macroeconomic indicators, or potential news events. Give enough context so they can generate highly targeted search queries.
        
        If the report is perfect and needs no improvements, simply say 'NO FEEDBACK'.
        """
    )

    user_prompt = HumanMessagePromptTemplate.from_template(
        """
        Original Market Data:
        {data_table}

        Generated Report:
        {generated_report}

        Please provide feedback on what is missing or needs deeper investigation.
        """
    )

    def __init__(self):
        self.model = init_chat_model(
            model="openai/gpt-oss-120b:free",
            model_provider="openai",
            temperature=0.1,
            max_tokens=1024,
            max_retries=3,
            api_key=os.getenv("OPENROUTER_API_KEY"),
            base_url="https://openrouter.ai/api/v1"
        )

        self.evaluator_agent = create_agent(
            model=self.model,
            tools=None,
            system_prompt=self.system_prompt,
            name="EvaluatorAgent"
        )

    def evaluate(self, data_table: list, generated_report: str) -> str:
        """Returns the feedback string."""
        linearised_data_table = linearise_table(data_table)
        
        query = self.user_prompt.format(
            data_table=linearised_data_table,
            generated_report=generated_report
        )
        
        result = self.evaluator_agent.invoke({"messages": [query]})
        return result["messages"][-1].content.strip()

# Uncomment to test this agent
# if __name__ == "__main__":
#     evaluator = EvaluatorAgent()

#     data_table = [
#         {"Date": "2021-06-23", "Product Name": "Dollar Index", "Symbol": "DXY00", "Open": 91.748, "High": 91.902, "Low": 91.513, "Close": 91.802, "Volume": 0},
#         {"Date": "2021-06-24", "Product Name": "Dollar Index", "Symbol": "DXY00", "Open": 91.799, "High": 91.906, "Low": 91.661, "Close": 91.814, "Volume": 0},
#         {"Date": "2021-06-23", "Product Name": "Gold", "Symbol": "XAUUSD", "Open": 1778.43, "High": 1793.84, "Low": 1774.34, "Close": 1778.16, "Volume": 6165},
#         {"Date": "2021-06-24", "Product Name": "Gold", "Symbol": "XAUUSD", "Open": 1778.18, "High": 1787.3, "Low": 1773.39, "Close": 1774.63, "Volume": 6062},
#         {"Date": "2021-06-23", "Product Name": "Silver", "Symbol": "XAGUSD", "Open": 25.754, "High": 26.232, "Low": 25.72, "Close": 25.867, "Volume": 4995},
#         {"Date": "2021-06-24", "Product Name": "Silver", "Symbol": "XAGUSD", "Open": 25.867, "High": 26.106, "Low": 25.815, "Close": 25.934, "Volume": 5021}
#     ]

#     generated_report = (
#         "On June 24, gold (XAUUSD) closed at $1,774.63, decreasing from the June 23 close of $1,778.16, "
#         "with a volume of 6062. This decline coincided with a strengthening US dollar, which reached 91.814, "
#         "and followed the release of Federal Reserve meeting minutes on June 23 indicating a potentially more "
#         "hawkish monetary policy stance and expectations of at least one rate hike in 2021. The dollar’s modest "
#         "rise was linked to a 0.2% drop in spot gold. Despite this downward pressure, Chinese customs data released "
#         "on June 24 revealing a 5% month-on-month increase in gold imports offered partial support, though insufficient "
#         "to offset the dollar’s influence. The absence of new geopolitical tensions also removed a typical catalyst for "
#         "safe-haven demand for gold."
#     )

#     print("Running Evaluation...")
#     feedback = evaluator.evaluate(data_table, generated_report)
    
#     print("\n=== Feedback ===")
#     print(feedback)