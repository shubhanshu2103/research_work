import time
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import GROQ_API_KEY, MODEL_NAME
from utils.logger import log_result
from utils.metrics import measure_latency, count_tokens, evaluate_quality

os.environ["GROQ_API_KEY"] = GROQ_API_KEY

from langgraph.graph import StateGraph, END
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage
from typing import TypedDict, List

class AgentState(TypedDict):
    messages: List
    task: str
    output: str

def run_langgraph(task):
    start_time = time.time()
    failure_mode = "none"
    output = ""
    completed = False

    try:
        llm = ChatGroq(
            model="llama-3.3-70b-versatile",
            api_key=GROQ_API_KEY,
            temperature=0.7
        )

        def researcher_node(state: AgentState):
            response = llm.invoke([
                HumanMessage(content=f"Research this topic "
                            f"thoroughly: {state['task']}")
            ])
            return {
                "messages": state["messages"] + [response],
                "output": response.content,
                "task": state["task"]
            }

        def writer_node(state: AgentState):
            response = llm.invoke([
                HumanMessage(
                    content=f"Based on this research: "
                           f"{state['output']}\n\n"
                           f"Produce a final structured answer "
                           f"for: {state['task']}"
                )
            ])
            return {
                "messages": state["messages"] + [response],
                "output": response.content,
                "task": state["task"]
            }

        graph = StateGraph(AgentState)
        graph.add_node("researcher", researcher_node)
        graph.add_node("writer", writer_node)
        graph.set_entry_point("researcher")
        graph.add_edge("researcher", "writer")
        graph.add_edge("writer", END)

        app = graph.compile()

        result = app.invoke({
            "messages": [],
            "task": task["prompt"],
            "output": ""
        })

        output = result["output"]
        completed = True

    except Exception as e:
        failure_mode = str(e)[:100]
        completed = False

    latency = measure_latency(start_time)
    tokens = count_tokens(output)
    quality = evaluate_quality(output)

    log_result(
        framework="LangGraph",
        task_id=task["id"],
        category=task["category"],
        completed=completed,
        quality=quality,
        latency=latency,
        tokens=tokens,
        failure=failure_mode,
        output=output
    )

    return output