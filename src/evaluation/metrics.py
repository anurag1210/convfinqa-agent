"""
Evaluation metrics for ConvFinQA agent.

Measures agent accuracy on the dev split using two metrics:

1. Exact match — predicted answer matches expected string exactly
   Used for simple lookup questions like "what was revenue in 2009?"

2. Numerical accuracy — predicted number within 1% of expected value
   Used for calculated answers like "14.1%" where rounding differs

Why two metrics:
    Exact match alone is too strict for calculated answers.
    Numerical accuracy alone misses text-based answers.
    Together they give a complete picture of agent performance.
"""

import re
from src.data.loader import load_dataset
from src.agent.agent import run_agent
from src.logger import get_logger

logger = get_logger(__name__)


def normalise_answer(answer: str) -> str:
    """Normalise answer string for comparison.

    Strips whitespace, removes trailing zeros, lowercase.
    Handles formats like "206588.0" vs "206588".

    Args:
        answer: Raw answer string from agent or dataset

    Returns:
        Normalised string for comparison
    """
    answer = str(answer).strip().lower()
    # Remove commas from numbers like "206,588"
    answer = answer.replace(",", "")
    # Remove trailing .0 from floats like "206588.0" -> "206588"
    answer = re.sub(r'\.0$', '', answer)
    # Remove dollar signs
    answer = answer.replace("$", "").strip()
    return answer


def extract_number(text: str) -> str:
    """Extract first number from verbose answer.

    Handles cases where agent gives full sentence instead of value.
    e.g. "The change was $35.80" -> "35.80"
    e.g. "decrease of $4 million" -> "-4"

    Args:
        text: Raw answer string possibly containing a sentence

    Returns:
        Extracted number string or original text if no number found
    """
    text = str(text).lower()
    # Remove common qualifier words
    text = text.replace("approximately", "").replace("about", "")

    # Check for negative context words
    is_negative = any(word in text for word in [
        "decrease", "decline", "loss", "negative", "reduced", "fell"
    ])

    # Find first number including negatives, decimals and percentages
    match = re.search(r'-?\d+\.?\d*%?', text)
    if match:
        result = match.group()
        # Add negative sign if context suggests decrease
        if is_negative and not result.startswith('-'):
            result = '-' + result
        return result
    return text


def exact_match(predicted: str, expected: str) -> bool:
    """Check if predicted answer matches expected.

    First tries direct normalised comparison.
    Falls back to extracting number from verbose answer.

    Args:
        predicted: Agent's answer
        expected: Ground truth answer from dataset

    Returns:
        True if answers match after normalisation
    """
    # Try direct normalised match first
    if normalise_answer(predicted) == normalise_answer(expected):
        return True

    # Fall back to extracting number from verbose answer
    # e.g. "The change was $35.80" should match "35.80"
    extracted = extract_number(predicted)
    return normalise_answer(extracted) == normalise_answer(expected)


def numerical_accuracy(predicted: str, executed: float, tolerance: float = 0.01) -> bool:
    """Check if predicted answer is within tolerance of expected value.

    Used for calculated answers where rounding may differ.
    Default tolerance of 1% handles percentage rounding differences.

    Args:
        predicted: Agent's answer string
        executed: Ground truth numerical value from executed_answers
        tolerance: Acceptable relative difference — default 1%

    Returns:
        True if predicted is within tolerance of executed
    """
    try:
        # Extract number from verbose answer first
        # e.g. "decrease of $4 million" -> "-4"
        predicted = extract_number(predicted)

        pred_str = str(predicted).replace("%", "").replace("$", "").replace(",", "").strip()
        pred_num = float(pred_str)

        # For percentage answers — executed_answers stores as decimal
        # e.g. 0.14136 means 14.136% — multiply by 100 for comparison
        if "%" in str(predicted):
            executed = executed * 100

        if executed == 0:
            return pred_num == 0

        relative_diff = abs(pred_num - executed) / abs(executed)
        return relative_diff <= tolerance

    except (ValueError, TypeError):
        # Cannot convert to number — not a numerical answer
        return False


def evaluate_record(record: dict) -> dict:
    """Evaluate agent on all questions in one record.

    Runs each question through the agent maintaining conversation
    history for multi-hop reasoning. Compares each answer against
    ground truth using both metrics.

    Args:
        record: Single dataset record with context, questions, answers

    Returns:
        Dict with per-question results and overall record accuracy
    """
    history = []
    results = []

    for i, (question, expected, executed) in enumerate(zip(
        record["questions"],
        record["answers"],
        record["executed_answers"]
    )):
        # Run agent with full conversation history
        predicted = run_agent(
            question=question,
            history=history,
            context=record["context"]
        )

        # Evaluate with both metrics
        em = exact_match(predicted, expected)
        na = numerical_accuracy(predicted, executed)

        # Correct if either metric passes
        correct = em or na

        results.append({
            "question": question,
            "expected": expected,
            "predicted": predicted,
            "exact_match": em,
            "numerical_accuracy": na,
            "correct": correct
        })

        logger.debug(
            f"Q{i+1}: '{question}' | "
            f"Expected: {expected} | "
            f"Got: {predicted} | "
            f"EM: {em} | NA: {na}"
        )

        # Update history for next question — enables multi-hop
        history.append({
            "question": question,
            "answer": predicted
        })

    correct_count = sum(1 for r in results if r["correct"])
    accuracy = correct_count / len(results) if results else 0

    return {
        "id": record["id"],
        "results": results,
        "accuracy": accuracy,
        "correct": correct_count,
        "total": len(results)
    }


def evaluate_dataset(
    records: list[dict],
    max_records: int = 50
) -> dict:
    """Evaluate agent on a sample of records.

    Args:
        records: List of records to evaluate
        max_records: Maximum records to evaluate — default 50
                     Full dev split (421) is expensive and slow

    Returns:
        Overall evaluation report with accuracy and error analysis
    """
    sample = records[:max_records]
    logger.info(f"Evaluating on {len(sample)} records")

    all_results = []
    failed_cases = []

    for i, record in enumerate(sample):
        logger.info(f"Evaluating record {i+1}/{len(sample)}: {record['id']}")

        record_result = evaluate_record(record)
        all_results.append(record_result)

        # Collect failure cases for error analysis in REPORT.md
        for r in record_result["results"]:
            if not r["correct"]:
                failed_cases.append({
                    "record_id": record["id"],
                    "question": r["question"],
                    "expected": r["expected"],
                    "predicted": r["predicted"]
                })

    # Calculate overall metrics
    total_questions = sum(r["total"] for r in all_results)
    total_correct = sum(r["correct"] for r in all_results)
    overall_accuracy = total_correct / total_questions if total_questions > 0 else 0

    exact_matches = sum(
        1 for r in all_results
        for q in r["results"]
        if q["exact_match"]
    )
    numerical_matches = sum(
        1 for r in all_results
        for q in r["results"]
        if q["numerical_accuracy"]
    )

    report = {
        "total_records": len(sample),
        "total_questions": total_questions,
        "total_correct": total_correct,
        "overall_accuracy": overall_accuracy,
        "exact_match_count": exact_matches,
        "numerical_accuracy_count": numerical_matches,
        "failed_cases": failed_cases[:10]
    }

    return report


def print_report(report: dict) -> None:
    """Print evaluation report in readable format."""
    print("\n" + "=" * 60)
    print("CONVFINQA EVALUATION REPORT")
    print("=" * 60)
    print(f"Records evaluated:     {report['total_records']}")
    print(f"Total questions:       {report['total_questions']}")
    print(f"Correct answers:       {report['total_correct']}")
    print(f"Overall accuracy:      {report['overall_accuracy']:.1%}")
    print(f"Exact matches:         {report['exact_match_count']}")
    print(f"Numerical matches:     {report['numerical_accuracy_count']}")
    print("\n--- FAILURE CASES (first 10) ---")
    for i, case in enumerate(report['failed_cases']):
        print(f"\n{i+1}. Record: {case['record_id']}")
        print(f"   Q: {case['question']}")
        print(f"   Expected: {case['expected']}")
        print(f"   Got:      {case['predicted']}")
    print("=" * 60)


if __name__ == "__main__":
    # Load dev split for evaluation
    # Dev split used — not train — to evaluate on unseen data
    records = load_dataset("data/convfinqa_dataset.json", split="dev")

    # Evaluate on first 50 records
    # Full 421 records is expensive — 50 gives meaningful signal
    report = evaluate_dataset(records, max_records=50)

    # Print results
    print_report(report)