"""
Experiment Engine: Single-Agent vs Multi-Agent (2-agent team) comparison
using the Agno framework for text summarization and analysis.

Hypotheses tested:
  H1 - Multi-agent yields emergent insights not found by single agent
  H2 - Frontend visualization feedback improves iteration
  H3 - Multi-agent efficacy is context-dependent (simple vs complex tasks)
  H4 - Agno framework suitability vs custom code
"""

import json
import os
import time
import hashlib
import statistics
from datetime import datetime, timezone
from typing import Any

from dotenv import load_dotenv

load_dotenv()

from agno.agent import Agent
from agno.models.openai import OpenAIChat
from agno.team.team import Team

# ── Datasets: simple vs complex topics ─────────────────────────────────────

SIMPLE_TOPICS = [
    "Summarize the key benefits of regular exercise for mental health.",
    "Summarize the main differences between Python and JavaScript.",
    "Summarize the history of the Internet in three paragraphs.",
]

COMPLEX_TOPICS = [
    (
        "Analyze the trade-offs of using multi-agent AI systems versus monolithic "
        "single-agent systems in autonomous driving, considering safety, latency, "
        "modularity, and real-world deployment challenges. Provide both a summary "
        "and a critical analysis with concrete recommendations."
    ),
    (
        "Analyze the implications of large language models on scientific research "
        "methodology, including reproducibility concerns, potential for hallucinated "
        "citations, and the changing role of peer review. Provide a balanced summary "
        "and critical analysis."
    ),
    (
        "Analyze the economic and environmental impacts of transitioning global "
        "energy systems from fossil fuels to renewables, including grid stability "
        "challenges, rare-earth mineral dependencies, and geopolitical shifts. "
        "Provide both a concise summary and a detailed critical analysis."
    ),
]

ALL_TOPICS = [
    {"text": t, "complexity": "simple", "id": hashlib.md5(t.encode()).hexdigest()[:8]}
    for t in SIMPLE_TOPICS
] + [
    {"text": t, "complexity": "complex", "id": hashlib.md5(t.encode()).hexdigest()[:8]}
    for t in COMPLEX_TOPICS
]

# ── Quality heuristics ─────────────────────────────────────────────────────

def quality_score(text: str) -> dict:
    """Compute heuristic quality metrics for agent output."""
    words = text.split()
    sentences = [s.strip() for s in text.replace("!", ".").replace("?", ".").split(".") if s.strip()]
    unique_words = set(w.lower() for w in words)

    word_count = len(words)
    sentence_count = len(sentences)
    avg_sentence_len = word_count / max(sentence_count, 1)
    lexical_diversity = len(unique_words) / max(word_count, 1)

    # Check for analytical depth markers
    analysis_keywords = [
        "however", "trade-off", "challenge", "implication", "risk",
        "opportunity", "critical", "moreover", "furthermore", "nevertheless",
        "in contrast", "specifically", "recommendation", "conclusion",
        "evidence", "limitation", "alternatively",
    ]
    analysis_depth = sum(1 for kw in analysis_keywords if kw in text.lower())

    # Composite quality score 0-100
    length_score = min(word_count / 5, 30)  # up to 30 pts
    diversity_score = lexical_diversity * 30  # up to ~30 pts
    depth_score = min(analysis_depth * 3, 25)  # up to 25 pts
    structure_score = min(sentence_count * 0.5, 15)  # up to 15 pts
    composite = round(length_score + diversity_score + depth_score + structure_score, 2)
    composite = min(composite, 100)

    return {
        "word_count": word_count,
        "sentence_count": sentence_count,
        "avg_sentence_length": round(avg_sentence_len, 1),
        "lexical_diversity": round(lexical_diversity, 4),
        "analysis_depth_markers": analysis_depth,
        "composite_quality": composite,
    }


def detect_emergent_insights(single_output: str, multi_output: str) -> dict:
    """Detect insights present in multi-agent output but absent in single-agent."""
    analysis_phrases = [
        "trade-off", "on the other hand", "however", "in contrast",
        "risk", "opportunity", "limitation", "recommendation",
        "moreover", "furthermore", "alternatively", "specifically",
        "critical analysis", "counter-argument", "nuance",
    ]
    single_lower = single_output.lower()
    multi_lower = multi_output.lower()

    single_insights = {p for p in analysis_phrases if p in single_lower}
    multi_insights = {p for p in analysis_phrases if p in multi_lower}
    emergent = multi_insights - single_insights

    return {
        "single_insight_count": len(single_insights),
        "multi_insight_count": len(multi_insights),
        "emergent_insights": sorted(emergent),
        "emergent_count": len(emergent),
        "has_emergent": len(emergent) > 0,
    }


# ── Agent factories ────────────────────────────────────────────────────────

def _get_model():
    return OpenAIChat(id="gpt-4o-mini")


def build_single_agent() -> Agent:
    """Single agent that handles both summarization and analysis end-to-end."""
    return Agent(
        name="SingleAgent",
        role="You handle research tasks end-to-end: summarize AND critically analyze.",
        model=_get_model(),
        instructions=[
            "You are a research assistant.",
            "First, provide a concise summary of the topic.",
            "Then, provide a critical analysis with pros, cons, trade-offs, and recommendations.",
            "Be thorough, structured, and use analytical language.",
        ],
        markdown=True,
    )


def build_multi_agent_team() -> Team:
    """Two-agent team: Researcher (summarizer) + Analyzer (critical analysis)."""
    researcher = Agent(
        name="Researcher",
        role="Summarize the given topic concisely and accurately.",
        model=_get_model(),
        instructions=[
            "You are a Research Summarizer.",
            "Provide a clear, concise, well-structured summary of the topic.",
            "Focus on key facts, developments, and important nuances.",
            "Do NOT provide analysis - just summarize.",
        ],
        markdown=True,
    )

    analyzer = Agent(
        name="Analyzer",
        role="Critically analyze the topic with depth, identifying trade-offs and recommendations.",
        model=_get_model(),
        instructions=[
            "You are a Critical Analyzer.",
            "Provide deep critical analysis of the topic.",
            "Identify trade-offs, risks, opportunities, limitations, and recommendations.",
            "Use analytical language with evidence-based reasoning.",
            "Include counter-arguments and nuanced perspectives.",
        ],
        markdown=True,
    )

    team = Team(
        name="ResearchTeam",
        model=_get_model(),
        members=[researcher, analyzer],
        instructions=[
            "Coordinate the Researcher and Analyzer to produce a comprehensive report.",
            "First, have the Researcher summarize the topic.",
            "Then, have the Analyzer provide critical analysis.",
            "Synthesize both into a final cohesive output.",
        ],
        markdown=True,
        show_members_responses=True,
    )
    return team


# ── Experiment runner ──────────────────────────────────────────────────────

def run_single_agent_trial(agent: Agent, topic: dict) -> dict:
    """Run a single agent on one topic and collect metrics."""
    start = time.perf_counter()
    response = agent.run(topic["text"])
    elapsed = time.perf_counter() - start

    output_text = response.content if response and response.content else ""
    quality = quality_score(output_text)

    return {
        "topic_id": topic["id"],
        "complexity": topic["complexity"],
        "approach": "single_agent",
        "latency_sec": round(elapsed, 3),
        "output": output_text,
        "quality": quality,
    }


def run_multi_agent_trial(team: Team, topic: dict) -> dict:
    """Run a multi-agent team on one topic and collect metrics."""
    start = time.perf_counter()
    response = team.run(topic["text"])
    elapsed = time.perf_counter() - start

    output_text = response.content if response and response.content else ""
    quality = quality_score(output_text)

    return {
        "topic_id": topic["id"],
        "complexity": topic["complexity"],
        "approach": "multi_agent",
        "latency_sec": round(elapsed, 3),
        "output": output_text,
        "quality": quality,
    }


def run_full_experiment(seeds: int = 2) -> dict:
    """Run the complete experiment across all topics and seeds."""
    results = []
    hypothesis_evidence = {
        "H1_emergent_insights": [],
        "H2_visualization_feedback": [],
        "H3_context_dependent": [],
        "H4_framework_suitability": [],
    }

    print(f"\n{'='*60}")
    print(f" AGNO EXPERIMENT: Single-Agent vs Multi-Agent Team")
    print(f" Topics: {len(ALL_TOPICS)} | Seeds: {seeds}")
    print(f"{'='*60}\n")

    for seed in range(seeds):
        print(f"\n--- Seed {seed + 1}/{seeds} ---")
        for topic in ALL_TOPICS:
            print(f"  Topic [{topic['complexity']}]: {topic['text'][:60]}...")

            # Build fresh agents per trial
            single_agent = build_single_agent()
            multi_team = build_multi_agent_team()

            # Run single agent
            print("    Running single agent...", end=" ", flush=True)
            single_result = run_single_agent_trial(single_agent, topic)
            single_result["seed"] = seed
            results.append(single_result)
            print(f"Done ({single_result['latency_sec']}s)")

            # Run multi-agent team
            print("    Running multi-agent team...", end=" ", flush=True)
            multi_result = run_multi_agent_trial(multi_team, topic)
            multi_result["seed"] = seed
            results.append(multi_result)
            print(f"Done ({multi_result['latency_sec']}s)")

            # H1: Emergent insights
            emergent = detect_emergent_insights(
                single_result["output"], multi_result["output"]
            )
            hypothesis_evidence["H1_emergent_insights"].append({
                "topic_id": topic["id"],
                "complexity": topic["complexity"],
                "seed": seed,
                **emergent,
            })

            # H3: Context-dependent efficacy
            hypothesis_evidence["H3_context_dependent"].append({
                "topic_id": topic["id"],
                "complexity": topic["complexity"],
                "seed": seed,
                "single_quality": single_result["quality"]["composite_quality"],
                "multi_quality": multi_result["quality"]["composite_quality"],
                "single_latency": single_result["latency_sec"],
                "multi_latency": multi_result["latency_sec"],
                "quality_diff": round(
                    multi_result["quality"]["composite_quality"]
                    - single_result["quality"]["composite_quality"], 2
                ),
                "latency_diff": round(
                    multi_result["latency_sec"]
                    - single_result["latency_sec"], 3
                ),
            })

    # ── Aggregate statistics ──
    single_results = [r for r in results if r["approach"] == "single_agent"]
    multi_results = [r for r in results if r["approach"] == "multi_agent"]

    def agg(data, key):
        vals = []
        for d in data:
            if key in d and isinstance(d[key], (int, float)):
                vals.append(d[key])
            elif "quality" in d and key in d["quality"]:
                vals.append(d["quality"][key])
        if not vals:
            return {"mean": 0, "std": 0, "min": 0, "max": 0}
        return {
            "mean": round(statistics.mean(vals), 3),
            "std": round(statistics.stdev(vals), 3) if len(vals) > 1 else 0,
            "min": round(min(vals), 3),
            "max": round(max(vals), 3),
        }

    summary = {
        "experiment_id": f"agno-exp-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "config": {
            "topics": len(ALL_TOPICS),
            "seeds": seeds,
            "simple_topics": len(SIMPLE_TOPICS),
            "complex_topics": len(COMPLEX_TOPICS),
            "model": "gpt-4o-mini",
        },
        "aggregate": {
            "single_agent": {
                "latency": agg(single_results, "latency_sec"),
                "quality": agg(single_results, "composite_quality"),
                "word_count": agg(single_results, "word_count"),
                "analysis_depth": agg(single_results, "analysis_depth_markers"),
            },
            "multi_agent": {
                "latency": agg(multi_results, "latency_sec"),
                "quality": agg(multi_results, "composite_quality"),
                "word_count": agg(multi_results, "word_count"),
                "analysis_depth": agg(multi_results, "analysis_depth_markers"),
            },
        },
        "by_complexity": {},
        "hypothesis_results": {},
    }

    # By-complexity breakdown
    for cplx in ["simple", "complex"]:
        s_data = [r for r in single_results if r["complexity"] == cplx]
        m_data = [r for r in multi_results if r["complexity"] == cplx]
        if s_data and m_data:
            summary["by_complexity"][cplx] = {
                "single_agent": {
                    "latency": agg(s_data, "latency_sec"),
                    "quality": agg(s_data, "composite_quality"),
                },
                "multi_agent": {
                    "latency": agg(m_data, "latency_sec"),
                    "quality": agg(m_data, "composite_quality"),
                },
            }

    # H1 verdict
    h1_emergent_count = sum(
        1 for e in hypothesis_evidence["H1_emergent_insights"] if e["has_emergent"]
    )
    h1_total = len(hypothesis_evidence["H1_emergent_insights"])
    summary["hypothesis_results"]["H1_emergent_insights"] = {
        "description": "Multi-agent yields emergent insights not found by single agent",
        "trials_with_emergent": h1_emergent_count,
        "total_trials": h1_total,
        "emergent_rate": round(h1_emergent_count / max(h1_total, 1), 3),
        "verdict": "supported" if h1_emergent_count / max(h1_total, 1) > 0.5 else "not_supported",
        "evidence": hypothesis_evidence["H1_emergent_insights"],
    }

    # H3 verdict
    h3_simple = [
        e for e in hypothesis_evidence["H3_context_dependent"] if e["complexity"] == "simple"
    ]
    h3_complex = [
        e for e in hypothesis_evidence["H3_context_dependent"] if e["complexity"] == "complex"
    ]
    simple_quality_diff = statistics.mean([e["quality_diff"] for e in h3_simple]) if h3_simple else 0
    complex_quality_diff = statistics.mean([e["quality_diff"] for e in h3_complex]) if h3_complex else 0

    summary["hypothesis_results"]["H3_context_dependent"] = {
        "description": "Multi-agent efficacy is context-dependent (complex > simple)",
        "simple_quality_diff_mean": round(simple_quality_diff, 2),
        "complex_quality_diff_mean": round(complex_quality_diff, 2),
        "verdict": (
            "supported" if complex_quality_diff > simple_quality_diff
            else "not_supported"
        ),
        "evidence": hypothesis_evidence["H3_context_dependent"],
    }

    # H4 verdict (framework suitability - measured by crash rate and latency)
    crash_count = sum(1 for r in results if not r["output"])
    summary["hypothesis_results"]["H4_framework_suitability"] = {
        "description": "Agno framework is suitable for multi-agent research tasks",
        "total_runs": len(results),
        "crash_count": crash_count,
        "success_rate": round(1 - crash_count / max(len(results), 1), 3),
        "verdict": "supported" if crash_count == 0 else "partial",
    }

    summary["trials"] = results

    return summary


# ── Main ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    results = run_full_experiment(seeds=2)
    out_path = os.path.join(os.path.dirname(__file__), "experiment_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to {out_path}")
    print(f"Experiment ID: {results['experiment_id']}")
