"""
ConvFinQA Agent module.

LangGraph-powered conversational agent that answers multi-hop
numerical reasoning questions over financial documents.

Architecture:
    START
      │
      ▼
    retrieve_context  ← context passed directly from selected record
      │
      ▼
    generate_answer   ← LLM reasons over context + history
      │               ← calls calculator tools if maths needed
      ▼
    END

Memory:
    Conversation history stored in state and passed to LLM
    on every question — enables multi-hop reasoning where
    Q2 can reference Q1 answer.
"""

from typing import TypedDict
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from langgraph.graph import StateGraph, END
from src.tools.calculator import add, subtract, multiply, divide, percentage_change
from src.logger import get_logger

logger = get_logger(__name__)

# Calculator tools available to the agent
TOOLS = [add, subtract, multiply, divide, percentage_change]

# System prompt — defines agent role and behaviour
SYSTEM_PROMPT = SYSTEM_PROMPT = SYSTEM_PROMPT = """You are a financial question-answering assistant.

Guidelines:
1. Answer based on the provided financial document context
2. Use conversation history to resolve references in follow-up questions
3. Use calculator tools for arithmetic — never guess
4. IMPORTANT: Return ONLY the numerical value or short answer.
   Do NOT include units, explanations or full sentences unless asked.
   Examples:
   - Return "206588" not "The net cash was $206,588"
   - Return "14.1%" not "The percentage change is 14.1%"
   - Return "-4" not "a decrease of $4 million"
5. If you cannot find the answer say "I cannot find this in the context"

CALCULATION EXAMPLES — follow these patterns exactly:

Q: "how much did X represent in relation to Y?" (X=120, Y=30)
→ divide(120, 30) = 4  [X is numerator, Y is denominator]

Q: "what percentage of total acres were in the US?" (US=126, total=1000)
→ divide(126, 1000) then multiply by 100 = 12.6%  [part/whole × 100]

Q: "what was the percentage change from 2015 to 2016?" (2015=100, 2016=110)
→ percentage_change(100, 110) = 10%  [old first, new second → ((110-100)/100) × 100]

Q: "what is X divided by Y?" (X=247, Y=1000)
→ divide(247, 1000) = 0.247  [raw ratio, do NOT multiply by 100]

Q: "what is that times 100?" (previous answer=0.247)
→ multiply(0.247, 100) = 24.7  [apply exactly once]

Q: "the value is 37.8 million, what was it?" 
→ 37.8  [respect the unit scale in the question — return millions as millions]
"""


class ConvFinQAState(TypedDict):
    """State object that flows through the LangGraph.

    Stores everything the agent needs at each step.
    History grows with each Q&A pair enabling multi-hop reasoning.
    """
    question: str        # current question from user
    history: list[dict]  # previous Q&A pairs — conversation memory
    context: str         # financial document context
    answer: str          # final answer returned to user
    vectorstore: object  # not used — kept for compatibility


def retrieve_context(state: ConvFinQAState) -> ConvFinQAState:
    """Context already provided from selected record.

    No ChromaDB retrieval needed — user selects record upfront
    via CLI. Context is fixed for the entire conversation.
    """
    logger.debug("Using provided context — no retrieval needed")
    return state


def generate_answer(state: ConvFinQAState) -> ConvFinQAState:
    """Generate answer using LLM with context and conversation history.

    Builds a prompt combining:
    - System prompt defining agent role
    - Financial document context
    - Conversation history for multi-hop reasoning
    - Current question

    LLM can call calculator tools if arithmetic is needed.

    Args:
        state: Current graph state with context populated

    Returns:
        Updated state with answer field populated
    """
    logger.debug(f"Generating answer for: {state['question']}")

    # Build conversation history string for prompt
    history_str = ""
    if state["history"]:
        history_str = "\n".join([
            f"Q: {turn['question']}\nA: {turn['answer']}"
            for turn in state["history"]
        ])
        history_str = f"\nPrevious conversation:\n{history_str}\n"

    # Build human message combining context + history + question
    human_message = f"""Financial document context:
{state['context']}
{history_str}
Current question: {state['question']}

Answer the question based on the context and conversation history above.
Use calculator tools for any arithmetic operations."""

    # Initialise LLM with calculator tools bound
    # Temperature 0 — deterministic outputs for financial data
    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0
    ).bind_tools(TOOLS)

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=human_message)
    ]

    response = llm.invoke(messages)

    # Handle tool calls if LLM decided to use calculator
    if response.tool_calls:
        logger.debug(f"LLM called tools: {[t['name'] for t in response.tool_calls]}")

        # Execute each tool call
        tool_results = []
        for tool_call in response.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]

            # Find and execute the right tool
            tool_map = {t.name: t for t in TOOLS}
            if tool_name in tool_map:
                result = tool_map[tool_name].invoke(tool_args)
                tool_results.append(str(result))
                logger.debug(f"Tool {tool_name}({tool_args}) = {result}")

        # Add tool results to messages for second LLM call
        messages.append(response)
        for i, tool_call in enumerate(response.tool_calls):
            messages.append(ToolMessage(
                content=tool_results[i],
                tool_call_id=tool_call["id"]
            ))

        # Second LLM call to formulate final answer with tool results
        final_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        final_response = final_llm.invoke(messages)
        answer = final_response.content

    else:
        # No tools needed — direct answer from context
        answer = response.content

    logger.debug(f"Answer: {answer}")
    return {**state, "answer": answer}


def build_agent() -> StateGraph:
    """Build and compile the LangGraph agent.

    Linear graph: retrieve_context → generate_answer → END
    LLM decides internally whether to use calculator tools.

    Returns:
        Compiled LangGraph agent
    """
    graph = StateGraph(ConvFinQAState)
    graph.add_node("retrieve_context", retrieve_context)
    graph.add_node("generate_answer", generate_answer)
    graph.set_entry_point("retrieve_context")
    graph.add_edge("retrieve_context", "generate_answer")
    graph.add_edge("generate_answer", END)
    return graph.compile()


# Compile once when module is imported — not on every question
_agent = build_agent()


def run_agent(
    question: str,
    history: list[dict],
    context: str
) -> str:
    """Run agent for one question in the conversation.

    Entry point called by main.py CLI.

    Args:
        question: Current question from user
        history: Previous Q&A pairs for multi-hop reasoning
        context: Financial document context from selected record

    Returns:
        Answer string to display to user
    """
    initial_state = ConvFinQAState(
        question=question,
        history=history,
        context=context,
        answer="",
        vectorstore=None
    )
    result = _agent.invoke(initial_state)
    return result["answer"]