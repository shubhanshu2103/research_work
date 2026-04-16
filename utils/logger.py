import csv
import time
import os

LOG_FILE = "results/results.csv"

def init_logger():
    os.makedirs("results", exist_ok=True)
    if not os.path.exists(LOG_FILE):
        with open(LOG_FILE, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "framework",
                "task_id", 
                "category",
                "completed",
                "quality_score",
                "latency_seconds",
                "tokens_used",
                "failure_mode",
                "output_preview"
            ])

def log_result(framework, task_id, category, completed,
               quality, latency, tokens, failure, output):
    with open(LOG_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            framework,
            task_id,
            category,
            completed,
            quality,
            round(latency, 2),
            tokens,
            failure,
            output[:200]  # first 200 chars only
        ])
    print(f" Logged: {framework} | {task_id} | "
          f"Completed={completed} | "
          f"Latency={round(latency,2)}s")