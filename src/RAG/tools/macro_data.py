from fredapi import Fred
from langchain.tools import tool
import os

@tool
def get_macro_data(query: str, start_date: str, end_date: str) -> str:
    """
    Useful for fetching historical macroeconomic data (like CPI, GDP, Interest Rates, or Unemployment).
    Input a descriptive search query (e.g., 'US Core PCE'), a start_date (YYYY-MM-DD), and an end_date (YYYY-MM-DD).
    """
    try:
        # Initialize the FRED client
        fred = Fred(api_key=os.getenv("FRED_API_KEY"))
        
        # Search FRED for the closest matching Series ID
        # We limit to 1 result to just grab the most relevant dataset
        search_results = fred.search(query, limit=1)

        if search_results is None or search_results.empty:
            return f"Could not find any economic data matching the query: {query}"
            
        series_id = search_results.index[0]
        series_title = search_results.iloc[0]['title']
        
        # Fetch the historical data using the identified ID and dates
        data = fred.get_series(series_id, observation_start=start_date, observation_end=end_date)
        
        if data.empty:
            return f"Found the metric '{series_title}' ({series_id}), but no data was recorded between {start_date} and {end_date}."
            
        # Format the data into a clean text string for the LLM to read
        formatted_data = f"Data for {series_title} ({series_id}):\n"
        for date, value in data.items():
            formatted_data += f"- {date.strftime('%Y-%m-%d')}: {value}\n"
            
        return formatted_data
        
    except Exception as e:
        return f"An error occurred while fetching FRED data: {str(e)}"