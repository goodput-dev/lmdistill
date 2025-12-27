#!/usr/bin/env python3
"""
LMDistill Interactive Demo
==========================
A visual demonstration of LMDistill's automated LLM model distillation capabilities.

Run with: python3 demo.py
"""

import sys
import time
import random
import math
from datetime import datetime
from typing import List, Tuple

# ANSI color codes
class Colors:
    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    ITALIC = "\033[3m"
    UNDERLINE = "\033[4m"

    # Regular colors
    BLACK = "\033[30m"
    RED = "\033[31m"
    GREEN = "\033[32m"
    YELLOW = "\033[33m"
    BLUE = "\033[34m"
    MAGENTA = "\033[35m"
    CYAN = "\033[36m"
    WHITE = "\033[37m"

    # Bright colors
    BRIGHT_BLACK = "\033[90m"
    BRIGHT_RED = "\033[91m"
    BRIGHT_GREEN = "\033[92m"
    BRIGHT_YELLOW = "\033[93m"
    BRIGHT_BLUE = "\033[94m"
    BRIGHT_MAGENTA = "\033[95m"
    BRIGHT_CYAN = "\033[96m"
    BRIGHT_WHITE = "\033[97m"

    # Background
    BG_BLACK = "\033[40m"
    BG_RED = "\033[41m"
    BG_GREEN = "\033[42m"
    BG_YELLOW = "\033[43m"
    BG_BLUE = "\033[44m"
    BG_MAGENTA = "\033[45m"
    BG_CYAN = "\033[46m"
    BG_WHITE = "\033[47m"


def clear_screen():
    print("\033[2J\033[H", end="")


def move_cursor(row: int, col: int):
    print(f"\033[{row};{col}H", end="")


def hide_cursor():
    print("\033[?25l", end="")


def show_cursor():
    print("\033[?25h", end="")


def type_text(text: str, delay: float = 0.02, color: str = ""):
    """Simulate typing effect."""
    for char in text:
        print(f"{color}{char}{Colors.RESET}", end="", flush=True)
        time.sleep(delay)


def print_header():
    """Print the LMDistill header."""
    header = f"""
{Colors.BRIGHT_CYAN}{Colors.BOLD}
    ██╗     ███╗   ███╗██████╗ ██╗███████╗████████╗██╗██╗     ██╗
    ██║     ████╗ ████║██╔══██╗██║██╔════╝╚══██╔══╝██║██║     ██║
    ██║     ██╔████╔██║██║  ██║██║███████╗   ██║   ██║██║     ██║
    ██║     ██║╚██╔╝██║██║  ██║██║╚════██║   ██║   ██║██║     ██║
    ███████╗██║ ╚═╝ ██║██████╔╝██║███████║   ██║   ██║███████╗███████╗
    ╚══════╝╚═╝     ╚═╝╚═════╝ ╚═╝╚══════╝   ╚═╝   ╚═╝╚══════╝╚══════╝
{Colors.RESET}
{Colors.DIM}    Automated LLM Model Distillation - Reduce costs by up to 90%{Colors.RESET}
"""
    print(header)


def print_box(title: str, content: List[str], width: int = 70, color: str = Colors.CYAN):
    """Print a styled box with title and content."""
    print(f"{color}{'─' * width}{Colors.RESET}")
    print(f"{color}│{Colors.RESET} {Colors.BOLD}{title}{Colors.RESET}")
    print(f"{color}{'─' * width}{Colors.RESET}")
    for line in content:
        print(f"{color}│{Colors.RESET} {line}")
    print(f"{color}{'─' * width}{Colors.RESET}")


def progress_bar(current: int, total: int, width: int = 40, label: str = "") -> str:
    """Generate a progress bar string."""
    percent = current / total
    filled = int(width * percent)
    bar = "█" * filled + "░" * (width - filled)
    return f"{label} [{Colors.GREEN}{bar}{Colors.RESET}] {percent*100:.1f}%"


def spinner_frames() -> List[str]:
    """Return spinner animation frames."""
    return ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]


def loading_animation(message: str, duration: float = 2.0):
    """Show a loading animation."""
    frames = spinner_frames()
    start = time.time()
    i = 0
    while time.time() - start < duration:
        print(f"\r{Colors.CYAN}{frames[i % len(frames)]}{Colors.RESET} {message}", end="", flush=True)
        time.sleep(0.1)
        i += 1
    print(f"\r{Colors.GREEN}✓{Colors.RESET} {message}")


def simulate_startup():
    """Simulate LMDistill startup sequence."""
    clear_screen()
    print_header()
    print()

    steps = [
        ("Initializing storage layer (sled)", 0.5),
        ("Loading embedding model (all-MiniLM-L6-v2)", 1.5),
        ("Starting HTTP server on 0.0.0.0:8000", 0.3),
        ("Initializing plugin engine (rhai)", 0.4),
        ("Starting clustering worker", 0.3),
        ("Starting judge worker", 0.3),
        ("Starting fine-tuning worker", 0.3),
        ("Loading tenant configurations", 0.2),
    ]

    print(f"{Colors.BOLD}Starting LMDistill...{Colors.RESET}\n")

    for step, duration in steps:
        loading_animation(step, duration)

    print()
    print(f"{Colors.BRIGHT_GREEN}{Colors.BOLD}✓ LMDistill ready!{Colors.RESET}")
    print(f"{Colors.DIM}  Listening on http://0.0.0.0:8000{Colors.RESET}")
    time.sleep(1)


def simulate_requests():
    """Simulate incoming API requests."""
    clear_screen()
    print_header()
    print()
    print(f"{Colors.BOLD}📡 Phase 1: Observation Mode{Colors.RESET}")
    print(f"{Colors.DIM}Collecting production traffic patterns...{Colors.RESET}\n")

    requests = [
        ("What is the capital of France?", "FAQ", 0.12),
        ("Translate 'hello' to Spanish", "Translation", 0.15),
        ("What's the weather like today?", "FAQ", 0.11),
        ("Review this Python code for bugs", "Code Review", 0.45),
        ("Summarize this article in 3 sentences", "Summarization", 0.28),
        ("What is 2 + 2?", "FAQ", 0.08),
        ("Write a haiku about programming", "Creative", 0.22),
        ("Explain quantum computing simply", "FAQ", 0.18),
        ("Debug this JavaScript function", "Code Review", 0.52),
        ("What's the population of Tokyo?", "FAQ", 0.10),
        ("Translate this paragraph to French", "Translation", 0.35),
        ("Summarize the key points", "Summarization", 0.25),
    ]

    print(f"{'Request':<45} {'Category':<15} {'Model':<12} {'Latency':<10} {'Cost'}")
    print(f"{Colors.DIM}{'─' * 95}{Colors.RESET}")

    total_cost = 0
    for i, (prompt, category, latency) in enumerate(requests):
        truncated = prompt[:40] + "..." if len(prompt) > 40 else prompt
        cost = random.uniform(0.002, 0.015)
        total_cost += cost

        # Simulate processing
        time.sleep(0.3)

        print(f"{Colors.WHITE}{truncated:<45}{Colors.RESET} ", end="")
        print(f"{Colors.YELLOW}{category:<15}{Colors.RESET} ", end="")
        print(f"{Colors.CYAN}gpt-4{Colors.RESET}        ", end="")
        print(f"{Colors.BRIGHT_BLACK}{latency:.2f}s{Colors.RESET}      ", end="")
        print(f"{Colors.RED}${cost:.4f}{Colors.RESET}")

        # Show progress
        if (i + 1) % 4 == 0:
            print(f"{Colors.DIM}  └─ Stored {i + 1} observations, embeddings cached{Colors.RESET}")

    print()
    print(f"{Colors.BRIGHT_YELLOW}📊 Observation Summary:{Colors.RESET}")
    print(f"   Total requests: {len(requests)}")
    print(f"   Total cost: {Colors.RED}${total_cost:.4f}{Colors.RESET}")
    print(f"   Avg latency: {sum(r[2] for r in requests)/len(requests):.2f}s")

    time.sleep(2)


def simulate_clustering():
    """Simulate HDBSCAN clustering analysis."""
    clear_screen()
    print_header()
    print()
    print(f"{Colors.BOLD}🔬 Phase 2: Analysis Mode{Colors.RESET}")
    print(f"{Colors.DIM}Running HDBSCAN clustering on embeddings...{Colors.RESET}\n")

    # Animated clustering visualization
    print(f"{Colors.CYAN}Clustering 10,000 observations...{Colors.RESET}\n")

    # Show pseudo-visualization of clustering
    points = []
    for _ in range(50):
        points.append((random.uniform(0, 1), random.uniform(0, 1)))

    # Animate clustering
    for iteration in range(5):
        cluster_viz = ""
        clusters = {
            0: Colors.RED,
            1: Colors.GREEN,
            2: Colors.BLUE,
            3: Colors.YELLOW,
            -1: Colors.BRIGHT_BLACK  # Noise
        }

        for i, (x, y) in enumerate(points):
            # Assign to cluster based on position (simplified)
            if x < 0.3 and y < 0.5:
                cluster = 0
            elif x > 0.6 and y < 0.5:
                cluster = 1
            elif y > 0.6:
                cluster = 2
            elif 0.3 < x < 0.6:
                cluster = 3
            else:
                cluster = -1

            col = int(x * 60) + 5
            row = int(y * 10) + 1
            print(f"\033[{row};{col}H{clusters[cluster]}●{Colors.RESET}", end="")

        print(f"\033[12;1H{Colors.CYAN}Iteration {iteration + 1}/5 - Optimizing cluster boundaries...{Colors.RESET}")
        time.sleep(0.5)

    print("\033[14;1H")
    print(f"{Colors.BRIGHT_GREEN}✓ Clustering complete!{Colors.RESET}\n")

    # Show discovered clusters
    clusters_found = [
        ("cluster_faq", "FAQ & General Questions", 4500, 0.2, "gpt-4o-mini", 95),
        ("cluster_code", "Code Review & Debugging", 2800, 0.7, "gpt-4", 10),
        ("cluster_translate", "Translation Tasks", 1500, 0.3, "gpt-4o-mini", 90),
        ("cluster_summarize", "Summarization", 1200, 0.4, "gpt-4o-mini", 85),
    ]

    print(f"{'Cluster ID':<20} {'Label':<25} {'Size':<8} {'Complexity':<12} {'Recommended':<15} {'Savings'}")
    print(f"{Colors.DIM}{'─' * 100}{Colors.RESET}")

    for cid, label, size, complexity, model, savings in clusters_found:
        time.sleep(0.3)
        savings_color = Colors.BRIGHT_GREEN if savings > 50 else Colors.YELLOW
        print(f"{Colors.CYAN}{cid:<20}{Colors.RESET} ", end="")
        print(f"{label:<25} ", end="")
        print(f"{Colors.WHITE}{size:<8}{Colors.RESET} ", end="")
        print(f"{Colors.YELLOW}{complexity:<12.1f}{Colors.RESET} ", end="")
        print(f"{Colors.MAGENTA}{model:<15}{Colors.RESET} ", end="")
        print(f"{savings_color}{savings}%{Colors.RESET}")

    time.sleep(2)


def simulate_routing():
    """Simulate semantic routing in action."""
    clear_screen()
    print_header()
    print()
    print(f"{Colors.BOLD}🎯 Phase 3: Production Mode{Colors.RESET}")
    print(f"{Colors.DIM}Intelligent routing based on discovered patterns...{Colors.RESET}\n")

    requests = [
        ("What is the capital of Japan?", "cluster_faq", "gpt-4o-mini", 0.95, 0.0001),
        ("Fix this null pointer exception", "cluster_code", "gpt-4", 0.88, 0.012),
        ("Translate 'goodbye' to German", "cluster_translate", "gpt-4o-mini", 0.92, 0.0002),
        ("What year did WW2 end?", "cluster_faq", "gpt-4o-mini", 0.97, 0.0001),
        ("Summarize this research paper", "cluster_summarize", "gpt-4o-mini", 0.89, 0.0005),
        ("Debug async/await issue", "cluster_code", "gpt-4", 0.91, 0.015),
        ("How tall is Mount Everest?", "cluster_faq", "gpt-4o-mini", 0.96, 0.0001),
        ("Convert this to TypeScript", "cluster_code", "gpt-4", 0.85, 0.018),
    ]

    original_cost = 0
    optimized_cost = 0

    for prompt, cluster, model, similarity, cost in requests:
        original = random.uniform(0.008, 0.02)
        original_cost += original
        optimized_cost += cost

        # Animated routing decision
        print(f"{Colors.BRIGHT_WHITE}▶ {prompt[:50]}{Colors.RESET}")
        time.sleep(0.2)

        # Show embedding lookup
        print(f"  {Colors.DIM}├─ Computing embedding...{Colors.RESET}", end="", flush=True)
        time.sleep(0.1)
        print(f" {Colors.GREEN}✓{Colors.RESET}")

        # Show cluster match
        print(f"  {Colors.DIM}├─ Searching clusters...{Colors.RESET}", end="", flush=True)
        time.sleep(0.1)
        print(f" {Colors.GREEN}✓{Colors.RESET} matched {Colors.CYAN}{cluster}{Colors.RESET} ({similarity:.0%} similarity)")

        # Show routing decision
        routed = model != "gpt-4"
        if routed:
            print(f"  {Colors.DIM}└─ Routing:{Colors.RESET} gpt-4 → {Colors.BRIGHT_GREEN}{model}{Colors.RESET} ", end="")
            savings = ((original - cost) / original) * 100
            print(f"({Colors.BRIGHT_GREEN}↓{savings:.0f}% cost{Colors.RESET})")
        else:
            print(f"  {Colors.DIM}└─ Using:{Colors.RESET} {Colors.YELLOW}{model}{Colors.RESET} (complex task)")

        print()
        time.sleep(0.3)

    # Summary
    savings_pct = ((original_cost - optimized_cost) / original_cost) * 100
    print(f"\n{Colors.BRIGHT_YELLOW}💰 Cost Comparison:{Colors.RESET}")
    print(f"   Without routing: {Colors.RED}${original_cost:.4f}{Colors.RESET}")
    print(f"   With routing:    {Colors.GREEN}${optimized_cost:.4f}{Colors.RESET}")
    print(f"   Savings:         {Colors.BRIGHT_GREEN}{savings_pct:.1f}%{Colors.RESET}")

    time.sleep(2)


def simulate_finetuning():
    """Simulate fine-tuning job creation."""
    clear_screen()
    print_header()
    print()
    print(f"{Colors.BOLD}🎓 Phase 4: Fine-tuning{Colors.RESET}")
    print(f"{Colors.DIM}Creating specialized models for high-volume patterns...{Colors.RESET}\n")

    # Select cluster for fine-tuning
    print(f"{Colors.CYAN}Analyzing cluster_faq (4,500 observations)...{Colors.RESET}\n")

    # Quality check
    loading_animation("Running LLM-as-Judge evaluation", 1.5)
    print(f"  {Colors.DIM}└─ Quality score: {Colors.GREEN}94.2%{Colors.RESET} (threshold: 80%)")
    print()

    # Generate training data
    loading_animation("Generating training data (100 examples)", 1.0)

    # Show sample training data
    print(f"\n{Colors.DIM}Sample training examples:{Colors.RESET}")
    examples = [
        ('What is the capital of France?', 'The capital of France is Paris.'),
        ('How many continents are there?', 'There are 7 continents on Earth.'),
        ('What is the largest planet?', 'Jupiter is the largest planet in our solar system.'),
    ]
    for prompt, response in examples:
        print(f"  {Colors.BRIGHT_BLACK}USER:{Colors.RESET} {prompt}")
        print(f"  {Colors.BRIGHT_BLACK}ASST:{Colors.RESET} {response[:50]}...")
        print()

    # Upload and create job
    loading_animation("Uploading training file to OpenAI", 0.8)
    loading_animation("Creating fine-tuning job", 0.5)

    print(f"\n{Colors.BRIGHT_GREEN}✓ Fine-tuning job created!{Colors.RESET}")
    print(f"  {Colors.DIM}Job ID:{Colors.RESET} ftjob-abc123xyz")
    print(f"  {Colors.DIM}Base model:{Colors.RESET} gpt-4o-mini")
    print(f"  {Colors.DIM}Training tokens:{Colors.RESET} 30,000")
    print(f"  {Colors.DIM}Estimated cost:{Colors.RESET} {Colors.YELLOW}$0.09{Colors.RESET}")
    print(f"  {Colors.DIM}Estimated time:{Colors.RESET} ~15 minutes")

    # Simulate progress
    print(f"\n{Colors.CYAN}Training progress:{Colors.RESET}")
    for i in range(0, 101, 10):
        bar = progress_bar(i, 100, 40)
        print(f"\r  {bar}", end="", flush=True)
        time.sleep(0.3)

    print(f"\n\n{Colors.BRIGHT_GREEN}✓ Fine-tuning complete!{Colors.RESET}")
    print(f"  {Colors.DIM}Fine-tuned model:{Colors.RESET} {Colors.MAGENTA}gpt-4o-mini:ft-cluster-faq{Colors.RESET}")

    time.sleep(2)


def simulate_dashboard():
    """Show a final dashboard with metrics."""
    clear_screen()
    print_header()
    print()
    print(f"{Colors.BOLD}📊 LMDistill Dashboard{Colors.RESET}")
    print(f"{Colors.DIM}Real-time metrics and cost savings{Colors.RESET}\n")

    # Metrics boxes
    metrics = f"""
    ┌─────────────────────────────────────────────────────────────────────────────┐
    │  {Colors.BOLD}REQUEST METRICS{Colors.RESET}                                                          │
    │                                                                             │
    │  Total Requests     {Colors.BRIGHT_WHITE}125,847{Colors.RESET}          Avg Latency      {Colors.BRIGHT_WHITE}0.18s{Colors.RESET}           │
    │  Requests/min       {Colors.BRIGHT_WHITE}2,340{Colors.RESET}            P99 Latency      {Colors.BRIGHT_WHITE}0.45s{Colors.RESET}           │
    │  Error Rate         {Colors.GREEN}0.02%{Colors.RESET}            Cache Hit Rate   {Colors.GREEN}94.2%{Colors.RESET}           │
    │                                                                             │
    ├─────────────────────────────────────────────────────────────────────────────┤
    │  {Colors.BOLD}ROUTING BREAKDOWN{Colors.RESET}                                                        │
    │                                                                             │
    │  {Colors.GREEN}████████████████████████████████████████{Colors.RESET}░░░░░░░░  {Colors.GREEN}78%{Colors.RESET} Routed to mini   │
    │  {Colors.YELLOW}███████████{Colors.RESET}░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░  {Colors.YELLOW}18%{Colors.RESET} Used GPT-4       │
    │  {Colors.BRIGHT_BLACK}██{Colors.RESET}░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░   {Colors.BRIGHT_BLACK}4%{Colors.RESET} Bypassed        │
    │                                                                             │
    ├─────────────────────────────────────────────────────────────────────────────┤
    │  {Colors.BOLD}COST ANALYSIS{Colors.RESET}                                                            │
    │                                                                             │
    │  Without LMDistill  {Colors.RED}$1,847.23{Colors.RESET}        Clusters           {Colors.CYAN}15{Colors.RESET}              │
    │  With LMDistill     {Colors.GREEN}$  187.45{Colors.RESET}        Fine-tuned Models  {Colors.CYAN}4{Colors.RESET}               │
    │  {Colors.BRIGHT_GREEN}Total Savings       $1,659.78 (89.8%){Colors.RESET}                              │
    │                                                                             │
    ├─────────────────────────────────────────────────────────────────────────────┤
    │  {Colors.BOLD}TOP CLUSTERS{Colors.RESET}                                                              │
    │                                                                             │
    │  1. FAQ Questions      {Colors.CYAN}████████████████████{Colors.RESET}  45,000 queries  {Colors.GREEN}↓95%{Colors.RESET}  │
    │  2. Code Review        {Colors.CYAN}████████████{Colors.RESET}            28,000 queries  {Colors.YELLOW}↓10%{Colors.RESET}  │
    │  3. Translation        {Colors.CYAN}██████{Colors.RESET}                  15,000 queries  {Colors.GREEN}↓90%{Colors.RESET}  │
    │  4. Summarization      {Colors.CYAN}█████{Colors.RESET}                   12,000 queries  {Colors.GREEN}↓85%{Colors.RESET}  │
    │                                                                             │
    └─────────────────────────────────────────────────────────────────────────────┘
"""
    print(metrics)

    time.sleep(3)


def print_summary():
    """Print final summary."""
    clear_screen()
    print_header()
    print()

    summary = f"""
{Colors.BOLD}🎉 Demo Complete!{Colors.RESET}

{Colors.CYAN}What you've seen:{Colors.RESET}

  {Colors.GREEN}✓{Colors.RESET} {Colors.BOLD}Observation Mode{Colors.RESET}
    Transparent proxy collecting production traffic

  {Colors.GREEN}✓{Colors.RESET} {Colors.BOLD}HDBSCAN Clustering{Colors.RESET}
    Automatic pattern discovery without manual labeling

  {Colors.GREEN}✓{Colors.RESET} {Colors.BOLD}Semantic Routing{Colors.RESET}
    Intelligent model selection based on query similarity

  {Colors.GREEN}✓{Colors.RESET} {Colors.BOLD}Fine-tuning Automation{Colors.RESET}
    One-click specialized model creation

  {Colors.GREEN}✓{Colors.RESET} {Colors.BOLD}Cost Savings Dashboard{Colors.RESET}
    Real-time visibility into optimization impact


{Colors.YELLOW}Try it yourself:{Colors.RESET}

  # Build from source
  {Colors.DIM}$ cargo build --release{Colors.RESET}

  # Start LMDistill
  {Colors.DIM}$ ./target/release/lmdistill all-in-one{Colors.RESET}

  # Make a request (drop-in OpenAI replacement)
  {Colors.DIM}$ curl http://localhost:8000/v1/chat/completions \\
      -H "Content-Type: application/json" \\
      -H "Authorization: Bearer $OPENAI_API_KEY" \\
      -d '{{"model": "gpt-4", "messages": [{{"role": "user", "content": "Hello!"}}]}}'{Colors.RESET}


{Colors.BRIGHT_CYAN}Learn more:{Colors.RESET} See documentation/ for full guides

"""
    print(summary)


def run_demo():
    """Run the complete demo."""
    try:
        hide_cursor()

        # Welcome screen
        clear_screen()
        print_header()
        print()
        print(f"{Colors.BOLD}Welcome to the LMDistill Demo!{Colors.RESET}")
        print()
        print(f"This demo will walk you through:")
        print(f"  {Colors.CYAN}1.{Colors.RESET} Startup sequence")
        print(f"  {Colors.CYAN}2.{Colors.RESET} Observation mode (collecting traffic)")
        print(f"  {Colors.CYAN}3.{Colors.RESET} HDBSCAN clustering analysis")
        print(f"  {Colors.CYAN}4.{Colors.RESET} Intelligent routing in action")
        print(f"  {Colors.CYAN}5.{Colors.RESET} Automated fine-tuning")
        print(f"  {Colors.CYAN}6.{Colors.RESET} Cost savings dashboard")
        print()
        print(f"{Colors.DIM}Press Enter to start (or Ctrl+C to exit)...{Colors.RESET}")
        input()

        # Run each phase
        simulate_startup()
        time.sleep(1)

        simulate_requests()
        time.sleep(1)

        simulate_clustering()
        time.sleep(1)

        simulate_routing()
        time.sleep(1)

        simulate_finetuning()
        time.sleep(1)

        simulate_dashboard()
        time.sleep(1)

        print_summary()

    except KeyboardInterrupt:
        print(f"\n\n{Colors.YELLOW}Demo interrupted.{Colors.RESET}")
    finally:
        show_cursor()


if __name__ == "__main__":
    # Check terminal capabilities
    if not sys.stdout.isatty():
        print("This demo requires an interactive terminal.")
        sys.exit(1)

    run_demo()
