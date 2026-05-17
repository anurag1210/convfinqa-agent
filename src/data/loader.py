"""Python Loader file to load the dataset"""

import json
from src.logger import get_logger

logger=get_logger(__name__)


def load_dataset(filepath:str,split:str="train")-> list[dict]:
    """Load and format ConvFinQA dataset from JSON file.

    Transforms raw nested JSON into a clean list of dicts where each
    dict represents one isolated financial document conversation.
    Each record contains the full document context and its Q&A dialogue.

    Args:
        filepath: Path to the convfinqa_dataset.json file
        split: Dataset split to load — "train" or "dev"
                Default is "train"

    Returns:
        List of dicts, each containing:
            - id: unique record identifier
            - context: combined pre_text + table + post_text as string
            - questions: list of conversational questions
            - answers: list of expected string answers
            - executed_answers: list of numerical ground truth values
    """

    logger.info(f"Loading the Dataset from the filepath")

    with open(filepath) as f:
        data=json.load(f)
    
    # ConvFinQA dataset uses train/dev/test splits
    # We use the train split which contains the full dataset
    
    if isinstance(data,dict):
        records_raw = data.get(split, [])
    else:
        records_raw = data

    records=[]
    for item in records_raw:
        # Join list of sentences into continuous text
        # LLM needs a single string not a Python list
        pre = item["doc"]["pre_text"]
        post = item["doc"]["post_text"]
    
        # Convert nested dict table to readable pipe-separated rows
        # so LLM can reason over financial figures naturally
        table = format_table(item["doc"]["table"])
    
        # Combine all three parts into one context string
        # Order mirrors original document layout: text → table → text
        context = f"{pre}\n\nFinancial Table:\n{table}\n\n{post}"

        # Store only what the agent needs — nothing more
        records.append({
            "id": item["id"],
            "context": context,
            "questions": item["dialogue"]["conv_questions"],
            "answers": item["dialogue"]["conv_answers"],
            #Numerical ground truth used for evaluation metrics
            "executed_answers": item["dialogue"]["executed_answers"]
        })
    logger.info(f"Loaded {len(records)} records")
    return records


def format_table(table_dict:dict)-> str:
    """Convert nested table dict to pipe-separated readable string.

    LLMs reason better over structured text than raw Python dicts.
    Pipe-separated format mirrors how financial tables appear in reports,
    making it natural for the LLM to locate specific values.

    Args:
        table_dict: Nested dict with years as keys, metrics as values
            Example: {"2009": {"net income": 103102.0}, "2008": {...}}

    Returns:
        Human-readable table string with header row and pipe separators
        Example:
            Metric | 2009 | 2008
            ------------------------------------------------------------
            net income | 103102.0 | 104222.0
    """
    if not table_dict:
        return "No table available"
    
    # Extract column headers (years) and row labels (metrics)
    years = list(table_dict.keys())
    metrics = list(table_dict[years[0]].keys())

    lines=[]
    #Header row with year columns
    lines.append("Metric | " + " | ".join(years))
    lines.append("-" * 60)

    # One row per metric across all years
    for metric in metrics:
        row = metric
        for year in years:
            # Use N/A if metric missing for a particular year
            value = table_dict[year].get(metric, "N/A")
            row += f" | {value}"
        lines.append(row)

    return "\n".join(lines)

    
def get_record_by_id(records: list[dict], record_id: str) -> dict | None:
    """Get a specific record by its unique ID.

    Used by the CLI and Streamlit UI when user selects a record
    to have a conversation about.

    Args:
        records: Full list of loaded records from load_dataset()
        record_id: Unique identifier e.g. "Single_JKHY/2009/page_28.pdf-3"

    Returns:
        Matching record dict or None if not found
    """
    for record in records:
        if record["id"] == record_id:
            return record

    # Log warning rather than raising exception
    # Allows graceful handling in CLI and UI
    logger.warning(f"Record {record_id} not found in dataset")
    return None