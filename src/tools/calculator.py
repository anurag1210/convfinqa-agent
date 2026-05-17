from langchain_core.tools import tool
from src.logger import get_logger

logger=get_logger(__name__)

@tool
def add(a: float, b: float) -> float:
    """Add two numbers together."""
    logger.debug(f"add({a}, {b}) = {a + b}")
    return a + b

@tool
def subtract(a: float, b: float) -> float:
    """Subtract b from a."""
    logger.debug(f"subtract({a}, {b}) = {a - b}")
    return a - b


@tool
def multiply(a: float, b: float) -> float:
    """Multiply two numbers together."""
    logger.debug(f"multiply({a}, {b}) = {a * b}")
    return a * b


@tool
def divide(a: float, b: float) -> float:
    """Divide a by b.

    Args:
        a: Numerator
        b: Denominator — must not be zero

    Returns:
        Result of division or 0.0 if b is zero
    """
    if b == 0:
        logger.warning("Division by zero attempted — returning 0.0")
        return 0.0
    logger.debug(f"divide({a}, {b}) = {a / b}")
    return a / b


@tool
def percentage_change(old_value: float, new_value: float) -> float:
    """Calculate percentage change from old to new value.

    Formula: ((new - old) / old) * 100

    Args:
        old_value: Starting value
        new_value: Ending value

    Returns:
        Percentage change as float e.g. 14.1 means 14.1%
    """
    if old_value == 0:
        logger.warning("Old value is zero — cannot calculate percentage change")
        return 0.0
    result = ((new_value - old_value) / old_value) * 100
    logger.debug(f"percentage_change({old_value}, {new_value}) = {result:.2f}%")
    return round(result, 4)


