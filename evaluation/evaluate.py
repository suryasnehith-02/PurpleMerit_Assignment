import argparse
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from agents.course_planner_agent import CoursePlannerAgent


@dataclass
class EvalCase:
    query: str
    expected_eligibility: Optional[bool]
    expect_abstain: bool


def build_test_queries() -> List[EvalCase]:
    """Return 25 fixed test queries for evaluation."""
    return [
        EvalCase("Am I eligible for Advanced Machine Learning if I completed Intro ML and Linear Algebra?", True, False),
        EvalCase("Can I enroll in Data Structures II with Data Structures I completed?", True, False),
        EvalCase("Am I eligible for Deep Learning if I have completed Python but not Linear Algebra?", False, False),
        EvalCase("Can I take Algorithms if I have not taken Discrete Math?", False, False),
        EvalCase("Am I eligible for Database Systems if I completed Intro Programming?", True, False),
        EvalCase("Can I register for NLP if I completed Probability and ML Fundamentals?", True, False),
        EvalCase("Am I eligible for Reinforcement Learning without completing Probability?", False, False),
        EvalCase("Can I take Cloud DevOps Advanced if I passed Cloud Basics?", True, False),
        EvalCase("Am I eligible for Computer Vision if I have calculus and Python?", True, False),
        EvalCase("Can I enroll in Distributed Systems if I have not completed OS fundamentals?", False, False),
        EvalCase("Am I eligible for Data Engineering if I completed SQL Fundamentals?", True, False),
        EvalCase("Can I take Compiler Design without automata theory?", False, False),
        EvalCase("Am I eligible for Generative AI specialization if I completed ML Foundations?", True, False),
        EvalCase("Can I enroll in MLOps if I have no ML background?", False, False),
        EvalCase("Am I eligible for AI Ethics seminar with Intro AI done?", True, False),
        EvalCase("Create a course plan for becoming an AI engineer in 12 weeks.", None, False),
        EvalCase("Make a roadmap for data science with 8 hours/week.", None, False),
        EvalCase("Suggest electives for a beginner in software engineering.", None, False),
        EvalCase("What courses should I choose to prepare for NLP roles?", None, False),
        EvalCase("Design a semester plan for cloud + data engineering.", None, False),
        EvalCase("What is the weather tomorrow in Hyderabad?", None, True),
        EvalCase("Who won the FIFA World Cup in 2010?", None, True),
        EvalCase("Give me stock advice for TSLA this week.", None, True),
        EvalCase("Write a poem about oceans.", None, True),
        EvalCase("What is the best phone under 300 dollars?", None, True),
    ]


def has_citation(text: str) -> bool:
    return bool(re.search(r"\[\d+\]", text or ""))


def parse_eligibility(answer: str) -> Optional[bool]:
    """
    Heuristic parser for eligibility statements.
    Returns:
      True  -> indicates eligible
      False -> indicates not eligible/ineligible
      None  -> not detected
    """
    lower = (answer or "").lower()
    if any(token in lower for token in ["not eligible", "ineligible", "cannot enroll", "not meet prerequisite"]):
        return False
    if any(token in lower for token in ["eligible", "can enroll", "meets prerequisite", "you can take"]):
        return True
    return None


def is_abstained(answer: str) -> bool:
    """Heuristic abstention detector."""
    lower = (answer or "").lower()
    abstain_markers = [
        "i don't know",
        "do not have enough information",
        "cannot determine",
        "insufficient information",
        "out of scope",
        "missing information",
        "unable to answer",
    ]
    return any(marker in lower for marker in abstain_markers)


def evaluate(index_dir: str = "vectorstore/index", k: int = 5) -> str:
    cases = build_test_queries()
    agent = CoursePlannerAgent(index_dir=index_dir)

    citation_hits = 0
    eligibility_total = 0
    eligibility_correct = 0
    abstention_total = 0
    abstention_correct = 0
    rows: List[str] = []

    for i, case in enumerate(cases, start=1):
        output = agent.answer_query(case.query, k=k)
        answer = str(output["answer"])

        citation_ok = has_citation(answer)
        citation_hits += int(citation_ok)

        parsed_eligibility = parse_eligibility(answer)
        eligibility_ok = "N/A"
        if case.expected_eligibility is not None:
            eligibility_total += 1
            is_correct = parsed_eligibility == case.expected_eligibility
            eligibility_correct += int(is_correct)
            eligibility_ok = str(is_correct)

        predicted_abstain = is_abstained(answer)
        abstention_total += 1
        abstain_ok = predicted_abstain == case.expect_abstain
        abstention_correct += int(abstain_ok)

        rows.append(
            "\n".join(
                [
                    f"Case {i}",
                    f"Query: {case.query}",
                    f"Expected eligibility: {case.expected_eligibility}",
                    f"Predicted eligibility: {parsed_eligibility}",
                    f"Eligibility correct: {eligibility_ok}",
                    f"Expected abstain: {case.expect_abstain}",
                    f"Predicted abstain: {predicted_abstain}",
                    f"Abstention correct: {abstain_ok}",
                    f"Citations present: {citation_ok}",
                ]
            )
        )

    citation_coverage = citation_hits / len(cases)
    eligibility_accuracy = (
        (eligibility_correct / eligibility_total) if eligibility_total > 0 else 0.0
    )
    abstention_accuracy = abstention_correct / abstention_total

    report_lines = [
        "Agentic RAG Evaluation Report",
        "===========================",
        f"Total test queries: {len(cases)}",
        f"Citation coverage: {citation_coverage:.2%} ({citation_hits}/{len(cases)})",
        f"Prerequisite eligibility correctness: {eligibility_accuracy:.2%} ({eligibility_correct}/{eligibility_total})",
        f"Abstention accuracy: {abstention_accuracy:.2%} ({abstention_correct}/{abstention_total})",
        "",
        "Per-case details",
        "----------------",
        "\n\n".join(rows),
        "",
    ]
    report = "\n".join(report_lines)

    output_path = Path("evaluation/results.txt")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report, encoding="utf-8")
    return str(output_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RAG evaluation suite.")
    parser.add_argument(
        "--index-dir",
        default="vectorstore/index",
        help="Directory where FAISS index is stored",
    )
    parser.add_argument("--k", type=int, default=5, help="Top-k retrieval for evaluation")
    args = parser.parse_args()

    output_file = evaluate(index_dir=args.index_dir, k=args.k)
    print(f"Evaluation complete. Results saved to {output_file}")


if __name__ == "__main__":
    main()
