import time
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import GROQ_API_KEY, MODEL_NAME
from utils.logger import log_result
from utils.metrics import measure_latency, count_tokens, evaluate_quality

os.environ["GROQ_API_KEY"] = GROQ_API_KEY

from crewai import Agent, Task, Crew, LLM

def run_crewai(task):
    start_time = time.time()
    failure_mode = "none"
    output = ""
    completed = False

    try:
        llm = LLM(
            model="groq/llama-3.3-70b-versatile",
            api_key=GROQ_API_KEY
        )

        researcher = Agent(
            role="Researcher",
            goal="Analyze and research the given topic thoroughly",
            backstory="Expert researcher with deep knowledge across domains",
            llm=llm,
            verbose=False
        )

        writer = Agent(
            role="Writer",
            goal="Produce clear structured output based on research",
            backstory="Expert technical writer who produces clean outputs",
            llm=llm,
            verbose=False
        )

        research_task = Task(
            description=task["prompt"],
            expected_output="A thorough researched response",
            agent=researcher
        )

        write_task = Task(
            description=f"Based on the research, produce a final "
                       f"structured output for: {task['prompt']}",
            expected_output="A well structured final answer",
            agent=writer
        )

        crew = Crew(
            agents=[researcher, writer],
            tasks=[research_task, write_task],
            verbose=False
        )

        result = crew.kickoff()
        output = str(result)
        completed = True

    except Exception as e:
        failure_mode = str(e)[:100]
        completed = False

    latency = measure_latency(start_time)
    tokens = count_tokens(output)
    quality = evaluate_quality(output)

    log_result(
        framework="CrewAI",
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