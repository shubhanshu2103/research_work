from utils.logger import init_logger
from runners.crewai_runner import run_crewai
from runners.autogen_runner import run_autogen
from runners.langgraph_runner import run_langgraph
from tasks.information_synthesis import TASKS as IS_TASKS
from tasks.code_generation import TASKS as CG_TASKS
from tasks.planning import TASKS as PL_TASKS

ALL_TASKS = IS_TASKS + CG_TASKS + PL_TASKS

RUNNERS = {
    "CrewAI": run_crewai,
    "AutoGen": run_autogen,
    "LangGraph": run_langgraph
}

if __name__ == "__main__":
    init_logger()
    print(" Starting benchmark runs...\n")

    for framework_name, runner in RUNNERS.items():
        print(f"\n{'='*40}")
        print(f"Running: {framework_name}")
        print(f"{'='*40}")

        for task in ALL_TASKS:
            print(f"\n→ Task: {task['id']} | {task['category']}")
            try:
                output = runner(task)
                print(f"  Output preview: {str(output)[:100]}")
            except Exception as e:
                print(f"   Error: {e}")

    print("\n All runs complete. Check results/results.csv")