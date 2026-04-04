from pydantic import BaseModel, Field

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