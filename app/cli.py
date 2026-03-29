import argparse
import json

from agents.course_planner_agent import CoursePlannerAgent
from agents.multi_agent_system import CoursePlanningCrew


def run_cli() -> None:
    parser = argparse.ArgumentParser(description="Agentic RAG for course planning")
    parser.add_argument("--query", required=True, help="Question to ask the system")
    parser.add_argument("--k", type=int, default=5, help="Top-k retrieved chunks")
    parser.add_argument(
        "--mode",
        choices=["single", "crew"],
        default="single",
        help="single: basic RAG pipeline, crew: 4-agent workflow",
    )
    parser.add_argument(
        "--student-info-json",
        default="{}",
        help="JSON object for Intake Agent, e.g. '{\"goal\":\"ML Engineer\"}'",
    )
    parser.add_argument(
        "--index-dir",
        default="vectorstore/index",
        help="Directory where FAISS index is stored",
    )
    args = parser.parse_args()

    if args.mode == "single":
        agent = CoursePlannerAgent(index_dir=args.index_dir)
        output = agent.answer_query(args.query, k=args.k)
        print(output["answer"])
        return

    student_info = json.loads(args.student_info_json)
    crew = CoursePlanningCrew(index_dir=args.index_dir)
    output = crew.run(question=args.query, student_info=student_info, k=args.k)
    print(output["plan"])
    print("\nVerification:", output["verification"])
    if output["intake"]["follow_up_questions"]:
        print("\nIntake follow-up questions:")
        for q in output["intake"]["follow_up_questions"]:
            print("-", q)
