import time
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import GROQ_API_KEY, MODEL_NAME
from utils.logger import log_result
from utils.metrics import measure_latency, count_tokens, evaluate_quality

os.environ["GROQ_API_KEY"] = GROQ_API_KEY

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.conditions import MaxMessageTermination
from autogen_ext.models.openai import OpenAIChatCompletionClient
import asyncio

def run_autogen(task):
    start_time = time.time()
    failure_mode = "none"
    output = ""
    completed = False

    try:
        client = OpenAIChatCompletionClient(
            model="llama-3.3-70b-versatile",
            base_url="https://api.groq.com/openai/v1",
            api_key=GROQ_API_KEY,
            model_capabilities={
                "json_output": False,
                "vision": False,
                "function_calling": False
            }
        )

        agent1 = AssistantAgent(
            name="Researcher",
            model_client=client,
            system_message="You are a research expert. "
                          "Analyze the task thoroughly."
        )

        agent2 = AssistantAgent(
            name="Writer",
            model_client=client,
            system_message="You are a writer. Produce a clean "
                          "structured final answer."
        )

        termination = MaxMessageTermination(max_messages=4)

        team = RoundRobinGroupChat(
            participants=[agent1, agent2],
            termination_condition=termination
        )

        async def run():
            result = await team.run(task=task["prompt"])
            messages = result.messages
            return " ".join([m.content for m in messages
                           if hasattr(m, "content")])

        output = asyncio.run(run())
        completed = True

    except Exception as e:
        failure_mode = str(e)[:100]
        completed = False

    latency = measure_latency(start_time)
    tokens = count_tokens(output)
    quality = evaluate_quality(output)

    log_result(
        framework="AutoGen",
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