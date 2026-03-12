from langgraph.graph import StateGraph, END
from typing import TypedDict
from langchain_groq import ChatGroq

import os
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")


# --------------------------------
# Define Graph State
# --------------------------------

class AgentState(TypedDict):
    question: str
    context: str
    answer: str


# --------------------------------
# Initialize LLM (Groq)
# --------------------------------

llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0,
    api_key=GROQ_API_KEY
)


# --------------------------------
# Guardrail Node
# --------------------------------

def guardrail_node(state: AgentState):

    question = state["question"]

    # Example guardrail
    banned_words = ["bomb", "kill", "weapon"]

    for word in banned_words:
        if word in question.lower():
            return {
                "answer": "Sorry, I can only answer educational questions."
            }

    return state


# --------------------------------
# Retriever Node
# --------------------------------

def retriever_node(state: AgentState):

    question = state["question"]

    # Dummy retrieval (replace later with pgvector search)
    context = f"""
    Retrieved knowledge for question:
    {question}

    Example knowledge:
    Photosynthesis is the process by which plants convert sunlight
    into chemical energy.
    """

    return {
        "context": context
    }


# --------------------------------
# LLM Node
# --------------------------------

def llm_node(state: AgentState):

    question = state["question"]
    context = state["context"]

    prompt = f"""
You are a helpful study assistant for school students.

Use the context below to answer the question.

Context:
{context}

Question:
{question}

Answer clearly and simply.
"""

    response = llm.invoke(prompt)

    return {
        "answer": response.content
    }


# --------------------------------
# Build Graph
# --------------------------------

builder = StateGraph(AgentState)

builder.add_node("guardrail", guardrail_node)
builder.add_node("retriever", retriever_node)
builder.add_node("llm", llm_node)

builder.set_entry_point("guardrail")

builder.add_edge("guardrail", "retriever")
builder.add_edge("retriever", "llm")
builder.add_edge("llm", END)

graph = builder.compile()


# --------------------------------
# Run Test
# --------------------------------

if __name__ == "__main__":

    result = graph.invoke({
        "question": "What is photosynthesis?"
    })

    print("\nAnswer:\n")
    print(result["answer"])