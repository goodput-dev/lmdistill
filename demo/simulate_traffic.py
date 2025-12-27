#!/usr/bin/env python3
"""
Traffic Simulator for LMDistill Demo
=====================================
Generates realistic LLM traffic patterns for testing clustering.

Usage: python3 simulate_traffic.py [--requests N] [--delay S]
"""

import argparse
import json
import random
import time
import sys
from concurrent.futures import ThreadPoolExecutor
from typing import List, Tuple

try:
    import requests
except ImportError:
    print("Please install requests: pip install requests")
    sys.exit(1)

# Traffic patterns with realistic distributions
PATTERNS = {
    "faq": {
        "weight": 0.40,  # 40% of traffic
        "prompts": [
            "What is the capital of {country}?",
            "How many {thing} are there?",
            "What is the population of {city}?",
            "When was {event} founded?",
            "Who invented {invention}?",
            "What is the meaning of {word}?",
            "How do you spell {word}?",
            "What year did {event} happen?",
            "Where is {place} located?",
            "What is the currency of {country}?",
        ],
        "vars": {
            "country": ["France", "Japan", "Brazil", "Germany", "India", "Australia"],
            "thing": ["continents", "oceans", "planets", "states in the USA", "countries in Europe"],
            "city": ["Tokyo", "New York", "London", "Paris", "Sydney", "Mumbai"],
            "event": ["Google", "Apple", "Microsoft", "Amazon", "Tesla", "Wikipedia"],
            "invention": ["the telephone", "the light bulb", "the internet", "the airplane"],
            "word": ["serendipity", "ephemeral", "ubiquitous", "paradigm", "synergy"],
            "place": ["Mount Everest", "the Eiffel Tower", "the Great Wall", "the Amazon River"],
        }
    },
    "code": {
        "weight": 0.25,  # 25% of traffic
        "prompts": [
            "Review this {language} code for bugs:\n```\n{code}\n```",
            "How do I fix this {error} in {language}?",
            "Convert this {lang1} code to {lang2}",
            "Explain what this {language} function does",
            "Write a {language} function to {task}",
            "Debug this async/await issue in {language}",
            "Optimize this {language} algorithm",
        ],
        "vars": {
            "language": ["Python", "JavaScript", "TypeScript", "Rust", "Go", "Java"],
            "error": ["NullPointerException", "TypeError", "IndexOutOfBounds", "MemoryError"],
            "lang1": ["Python", "JavaScript"],
            "lang2": ["TypeScript", "Go", "Rust"],
            "code": ["def foo(x):\n    return x * 2", "const bar = (x) => x + 1", "fn main() { println!(\"Hello\"); }"],
            "task": ["sort a list", "parse JSON", "make an HTTP request", "read a file"],
        }
    },
    "translation": {
        "weight": 0.15,  # 15% of traffic
        "prompts": [
            "Translate '{phrase}' to {language}",
            "How do you say '{phrase}' in {language}?",
            "Translate this paragraph to {language}: {text}",
            "What is the {language} word for '{word}'?",
        ],
        "vars": {
            "phrase": ["hello", "goodbye", "thank you", "how are you", "good morning"],
            "language": ["Spanish", "French", "German", "Japanese", "Chinese", "Italian"],
            "text": ["The weather is nice today.", "I love programming.", "Where is the train station?"],
            "word": ["love", "friend", "family", "home", "work"],
        }
    },
    "summarization": {
        "weight": 0.12,  # 12% of traffic
        "prompts": [
            "Summarize this article in 3 sentences",
            "What are the key points of this text?",
            "Give me a TL;DR of this document",
            "Extract the main ideas from this passage",
            "Create bullet points from this content",
        ],
        "vars": {}
    },
    "creative": {
        "weight": 0.08,  # 8% of traffic
        "prompts": [
            "Write a haiku about {topic}",
            "Create a short story about {topic}",
            "Write a limerick about {topic}",
            "Compose a poem about {topic}",
            "Write a joke about {topic}",
        ],
        "vars": {
            "topic": ["programming", "coffee", "cats", "the ocean", "space", "time"],
        }
    },
}


def generate_prompt(pattern_name: str) -> str:
    """Generate a random prompt from a pattern."""
    pattern = PATTERNS[pattern_name]
    template = random.choice(pattern["prompts"])

    # Fill in variables
    for var, options in pattern.get("vars", {}).items():
        if "{" + var + "}" in template:
            template = template.replace("{" + var + "}", random.choice(options))

    return template


def select_pattern() -> str:
    """Select a pattern based on weights."""
    r = random.random()
    cumulative = 0
    for name, pattern in PATTERNS.items():
        cumulative += pattern["weight"]
        if r <= cumulative:
            return name
    return "faq"  # fallback


def make_request(base_url: str, api_key: str, model: str = "gpt-4") -> Tuple[bool, float, str]:
    """Make a single request to LMDistill."""
    pattern = select_pattern()
    prompt = generate_prompt(pattern)

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 100,
    }

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }

    start = time.time()
    try:
        response = requests.post(
            f"{base_url}/v1/chat/completions",
            json=payload,
            headers=headers,
            timeout=30,
        )
        latency = time.time() - start
        success = response.status_code == 200
        return success, latency, pattern
    except Exception as e:
        return False, 0, pattern


def print_progress(current: int, total: int, successes: int, pattern_counts: dict):
    """Print progress bar and stats."""
    pct = current / total
    bar_width = 40
    filled = int(bar_width * pct)
    bar = "█" * filled + "░" * (bar_width - filled)

    pattern_str = " | ".join(f"{k}:{v}" for k, v in sorted(pattern_counts.items()))

    print(f"\r[{bar}] {current}/{total} ({pct*100:.1f}%) | ✓ {successes} | {pattern_str}", end="", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Simulate LLM traffic for LMDistill")
    parser.add_argument("--url", default="http://localhost:8000", help="LMDistill URL")
    parser.add_argument("--api-key", default="test-key", help="API key")
    parser.add_argument("--requests", type=int, default=100, help="Number of requests")
    parser.add_argument("--delay", type=float, default=0.1, help="Delay between requests (seconds)")
    parser.add_argument("--parallel", type=int, default=4, help="Parallel workers")
    parser.add_argument("--model", default="gpt-4", help="Model to request")
    args = parser.parse_args()

    print(f"""
╔══════════════════════════════════════════════════════════════════╗
║                   LMDistill Traffic Simulator                    ║
╠══════════════════════════════════════════════════════════════════╣
║  Target:     {args.url:<50} ║
║  Requests:   {args.requests:<50} ║
║  Model:      {args.model:<50} ║
║  Parallel:   {args.parallel:<50} ║
╚══════════════════════════════════════════════════════════════════╝
""")

    # Check connectivity
    print("Checking connectivity...", end=" ")
    try:
        r = requests.get(f"{args.url}/health", timeout=5)
        if r.status_code == 200:
            print("✓ Connected")
        else:
            print(f"✗ Got status {r.status_code}")
            sys.exit(1)
    except Exception as e:
        print(f"✗ Failed: {e}")
        print("\nMake sure LMDistill is running:")
        print("  cargo run --release -- all-in-one")
        sys.exit(1)

    print("\nGenerating traffic...\n")

    successes = 0
    pattern_counts = {name: 0 for name in PATTERNS}
    latencies = []

    for i in range(args.requests):
        success, latency, pattern = make_request(args.url, args.api_key, args.model)
        if success:
            successes += 1
            latencies.append(latency)
        pattern_counts[pattern] += 1
        print_progress(i + 1, args.requests, successes, pattern_counts)
        time.sleep(args.delay)

    print("\n\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Total Requests:    {args.requests}")
    print(f"Successful:        {successes} ({successes/args.requests*100:.1f}%)")
    if latencies:
        print(f"Avg Latency:       {sum(latencies)/len(latencies)*1000:.1f}ms")
        print(f"P50 Latency:       {sorted(latencies)[len(latencies)//2]*1000:.1f}ms")
        print(f"P99 Latency:       {sorted(latencies)[int(len(latencies)*0.99)]*1000:.1f}ms")
    print("\nPattern Distribution:")
    for name, count in sorted(pattern_counts.items(), key=lambda x: -x[1]):
        bar = "█" * int(count / args.requests * 40)
        print(f"  {name:<15} {bar} {count}")

    print("\nNow trigger clustering to see patterns emerge:")
    print(f"  curl -X POST {args.url}/api/clusters/trigger -d '{{\"tenant_id\":\"default\"}}'")


if __name__ == "__main__":
    main()
