import time

def measure_latency(start_time):
    return time.time() - start_time

def count_tokens(text):
    # Simple approximation: 1 token ≈ 4 characters
    return len(text) // 4

def evaluate_quality(output):
    """
    Simple rule-based quality scorer (1-5):
    5 = long, structured, complete
    3 = medium length, partial structure  
    1 = too short or empty
    """
    if not output or len(output) < 50:
        return 1
    elif len(output) < 200:
        return 2
    elif len(output) < 400:
        return 3
    elif len(output) < 700:
        return 4
    else:
        return 5