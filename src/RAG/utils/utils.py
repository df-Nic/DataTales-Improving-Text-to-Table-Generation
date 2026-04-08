from src.RAG.models.response_structure import DataRetrieved

def linearise_table(table_data: list[dict]) -> str:
    """
    Render every raw table row with explicit fields.
    """

    header = [
        "Date | Product Name | Symbol | Open | High | Low | Close | Volume",
    ]
    row_lines = []
    for index, row in enumerate(table_data, start=1):
        row_lines.append(
            f"{row.get('Date')} | "
            f"{row.get('Product Name')} | "
            f"{row.get('Symbol')} | "
            f"{format_value(row.get('Open'))} | "
            f"{format_value(row.get('High'))} | "
            f"{format_value(row.get('Low'))} | "
            f"{format_value(row.get('Close'))} | "
            f"{format_value(row.get('Volume'))}"
        )
    return "\n".join(header + row_lines)

def linearise_response(response: DataRetrieved) -> str:
        """
        Linearises the response from the retrieval agent.
        """

        linearized_text = "Context:\n\n"
    
        if (response is None):
            return "No context available."

        for i, finding in enumerate(response.detailed_findings, start=1):
            linearized_text += f"Description: {finding.primary_findings}\n"
            
            # Join lists into clean, comma-separated or numbered strings
            events_str = ", ".join(finding.key_events)
            linearized_text += f"Key Events: {events_str}\n"
            
            entities_str = ", ".join(finding.key_entities)
            linearized_text += f"Key Entities: {entities_str}\n"
        
        return linearized_text


def linearise_queries(queries: list[dict]) -> str:
    """
    Formats a list of query dictionaries into a clean, bulleted string.
    """
    if not queries:
        return "No past queries provided."
    
    return "\n".join([f"- {q.get('query', '')}" for q in queries])

def format_value(value) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4f}".rstrip("0").rstrip(".")
    return str(value)