import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from vectorstore.faiss_store import load_faiss_index


@dataclass
class IntakeResult:
    student_info: Dict[str, str]
    missing_fields: List[str]
    follow_up_questions: List[str]


class IntakeAgent:
    """Collects required student profile fields before planning."""

    REQUIRED_FIELDS = [
        "goal",
        "current_level",
        "time_per_week_hours",
        "timeline_weeks",
        "constraints",
    ]

    QUESTION_MAP = {
        "goal": "What is your learning goal (e.g., ML engineer, data scientist, AI app developer)?",
        "current_level": "What is your current level (beginner/intermediate/advanced)?",
        "time_per_week_hours": "How many hours per week can you study?",
        "timeline_weeks": "What is your target timeline in weeks?",
        "constraints": "Any constraints (budget, prerequisites, preferred providers, or schedule limits)?",
    }

    def run(self, student_info: Optional[Dict[str, str]]) -> IntakeResult:
        student_info = student_info or {}
        missing_fields = [f for f in self.REQUIRED_FIELDS if not student_info.get(f)]
        follow_up = [self.QUESTION_MAP[f] for f in missing_fields]
        return IntakeResult(
            student_info=student_info,
            missing_fields=missing_fields,
            follow_up_questions=follow_up,
        )


class RetrieverAgent:
    """Retrieves top-k catalog chunks from FAISS."""

    def __init__(self, index_dir: str = "vectorstore/index") -> None:
        self.vectorstore = load_faiss_index(index_dir=index_dir)

    def run(self, question: str, k: int = 5) -> List[Document]:
        return self.vectorstore.similarity_search(question, k=k)


class PlannerAgent:
    """Generates a structured course plan from retrieved context."""

    def __init__(self, model: str = "gpt-4o-mini") -> None:
        self.llm = None
        if os.getenv("OPENAI_API_KEY"):
            self.llm = ChatOpenAI(model=model, temperature=0)

    @staticmethod
    def _format_context(chunks: List[Document]) -> str:
        rows = []
        for i, doc in enumerate(chunks, start=1):
            source = doc.metadata.get("source", "unknown_source")
            page = doc.metadata.get("page_number", doc.metadata.get("page", "n/a"))
            text = doc.page_content.strip().replace("\n", " ")
            rows.append(f"[{i}] source={source}, page={page}\n{text}")
        return "\n\n".join(rows)

    @staticmethod
    def _format_student_info(student_info: Dict[str, str]) -> str:
        if not student_info:
            return "No student profile provided."
        return "\n".join([f"- {k}: {v}" for k, v in student_info.items()])

    def run(self, question: str, chunks: List[Document], student_info: Dict[str, str]) -> str:
        context = self._format_context(chunks)
        profile = self._format_student_info(student_info)

        if self.llm is None:
            return (
                "Answer:\nLLM is not configured.\n\n"
                "Why:\nOPENAI_API_KEY is missing, so the planner cannot synthesize a plan.\n\n"
                "Citations:\nUse retrieved chunk references [1]-[5].\n\n"
                "Clarifying questions:\n- Please set OPENAI_API_KEY and retry.\n\n"
                "Assumptions:\n- Retrieval results are available in memory.\n"
            )

        system_prompt = (
            "You are Planner Agent in a multi-agent academic planning system. "
            "Use only provided context and cite claims as [n]. "
            "Return exactly these sections:\n"
            "Answer:\nWhy:\nCitations:\nClarifying questions:\nAssumptions:"
        )
        user_prompt = (
            f"Student profile:\n{profile}\n\n"
            f"Question:\n{question}\n\n"
            f"Retrieved catalog chunks:\n{context}\n\n"
            "Requirements:\n"
            "1) Build a practical course plan tailored to profile.\n"
            "2) Every concrete claim must include citation markers [n].\n"
            "3) In Citations section, map [n] to source and page.\n"
        )
        resp = self.llm.invoke(
            [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
        )
        return resp.content


class VerifierAgent:
    """Checks whether structured output has sections and citation support."""

    REQUIRED_HEADERS = [
        "Answer:",
        "Why:",
        "Citations:",
        "Clarifying questions:",
        "Assumptions:",
    ]

    @staticmethod
    def _extract_valid_indices(chunks: List[Document]) -> set:
        return set(range(1, len(chunks) + 1))

    def run(self, response_text: str, chunks: List[Document]) -> Dict[str, object]:
        issues: List[str] = []
        for header in self.REQUIRED_HEADERS:
            if header not in response_text:
                issues.append(f"Missing required section: {header}")

        cited_ids = set(int(x) for x in re.findall(r"\[(\d+)\]", response_text))
        valid_ids = self._extract_valid_indices(chunks)
        invalid_ids = sorted(cited_ids - valid_ids)
        if invalid_ids:
            issues.append(f"Invalid citation ids: {invalid_ids}")

        answer_section = response_text.split("Why:")[0] if "Why:" in response_text else response_text
        has_citation_in_answer = bool(re.search(r"\[\d+\]", answer_section))
        if not has_citation_in_answer:
            issues.append("Answer section has no citation markers.")

        return {
            "is_valid": len(issues) == 0,
            "issues": issues,
            "citation_ids": sorted(cited_ids),
        }


class CoursePlanningCrew:
    """
    LangChain-style multi-agent orchestration:
    1) Intake Agent
    2) Retriever Agent
    3) Planner Agent
    4) Verifier Agent
    """

    def __init__(self, index_dir: str = "vectorstore/index") -> None:
        self.intake_agent = IntakeAgent()
        self.retriever_agent = RetrieverAgent(index_dir=index_dir)
        self.planner_agent = PlannerAgent()
        self.verifier_agent = VerifierAgent()

    def run(
        self,
        question: str,
        student_info: Optional[Dict[str, str]] = None,
        k: int = 5,
    ) -> Dict[str, object]:
        intake = self.intake_agent.run(student_info)
        retrieved = self.retriever_agent.run(question=question, k=k)
        plan = self.planner_agent.run(
            question=question,
            chunks=retrieved,
            student_info=intake.student_info,
        )
        verification = self.verifier_agent.run(plan, retrieved)

        return {
            "intake": {
                "missing_fields": intake.missing_fields,
                "follow_up_questions": intake.follow_up_questions,
            },
            "plan": plan,
            "verification": verification,
            "retrieved_chunks": retrieved,
        }
