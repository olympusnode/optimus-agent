from fastapi import FastAPI
import requests
import os
from langgraph.graph import StateGraph
from typing import TypedDict

app = FastAPI()

HYPERBOLIC_API_KEY = os.getenv("HYPERBOLIC_API_KEY")
HYPERBOLIC_URL = "https://api.hyperbolic.xyz/v1/chat/completions"

class State(TypedDict):
    news: str
    analysis: str
    decision: str

def llm(messages):
    res = requests.post(
        HYPERBOLIC_URL,
        headers={
            "Authorization": f"Bearer {HYPERBOLIC_API_KEY}",
            "Content-Type": "application/json"
        },
        json={
            "model": "meta-llama/Meta-Llama-3.1-70B-Instruct",
            "messages": messages,
            "temperature": 0.2
        }
    )
    return res.json()["choices"][0]["message"]["content"]

def analyze(state: State):
    return {
        "analysis": llm([
            {"role": "system", "content": "You are a crypto analyst."},
            {"role": "user", "content": state["news"]}
        ])
    }

def decide(state: State):
    return {
        "decision": llm([
            {"role": "system", "content": "You are a crypto trader."},
            {"role": "user", "content": f"""
Analysis:
{state['analysis']}

Give signal: BUY / SELL / HOLD
Short reason.
"""}
        ])
    }

graph = StateGraph(State)
graph.add_node("analyze", analyze)
graph.add_node("decide", decide)
graph.set_entry_point("analyze")
graph.add_edge("analyze", "decide")
agent = graph.compile()

@app.post("/invoke")
def invoke(payload: dict):
    return agent.invoke({"news": payload.get("news", "")})
