import re
from typing import Dict, List

import streamlit as st

from agents.course_planner_agent import CoursePlannerAgent


def parse_structured_sections(text: str) -> Dict[str, str]:
    """Parse required sections from model output."""
    headers = [
        "Answer:",
        "Why:",
        "Citations:",
        "Clarifying questions:",
        "Assumptions:",
    ]
    sections: Dict[str, str] = {h[:-1]: "" for h in headers}

    for i, header in enumerate(headers):
        start = text.find(header)
        if start == -1:
            continue
        start += len(header)
        end = len(text)
        if i + 1 < len(headers):
            next_start = text.find(headers[i + 1], start)
            if next_start != -1:
                end = next_start
        sections[header[:-1]] = text[start:end].strip()

    if not any(sections.values()):
        sections["Answer"] = text.strip()
    return sections


def extract_clarifying_questions(section_text: str) -> List[str]:
    if not section_text:
        return []
    lines = [line.strip() for line in section_text.splitlines() if line.strip()]
    cleaned = []
    for line in lines:
        line = re.sub(r"^[-*\d\.\)\s]+", "", line).strip()
        if line:
            cleaned.append(line)
    return cleaned


def main() -> None:
    st.set_page_config(page_title="Course Planning RAG", page_icon="🎓", layout="centered")
    st.title("🎓 Agentic RAG Course Planner")
    st.write("Ask a course planning question and get an answer with citations.")

    with st.sidebar:
        st.subheader("Settings")
        index_dir = st.text_input("FAISS index directory", value="vectorstore/index")
        top_k = st.slider("Top-k chunks", min_value=1, max_value=10, value=5, step=1)

    question = st.text_area(
        "Your question",
        placeholder="Example: Build a 12-week plan to become an ML engineer.",
        height=120,
    )

    if st.button("Get Answer", type="primary"):
        if not question.strip():
            st.warning("Please enter a question.")
            return

        try:
            agent = CoursePlannerAgent(index_dir=index_dir)
            output = agent.answer_query(question, k=top_k)
            raw_answer = str(output.get("answer", "")).strip()
            sections = parse_structured_sections(raw_answer)

            st.subheader("Answer")
            st.write(sections.get("Answer", ""))

            st.subheader("Citations")
            parsed_citations = sections.get("Citations", "").strip()
            citations = output.get("citations", [])
            if parsed_citations:
                st.text(parsed_citations)
            elif citations:
                for cite in citations:
                    st.write(f"- {cite}")
            else:
                st.info("No citations available.")

            st.subheader("Clarifying questions")
            clarifying = extract_clarifying_questions(
                sections.get("Clarifying questions", "")
            )
            if clarifying:
                for q in clarifying:
                    st.write(f"- {q}")
            else:
                st.write("No clarifying questions.")

            with st.expander("Full structured output"):
                st.text(raw_answer)

        except Exception as exc:
            st.error(f"Error: {exc}")


if __name__ == "__main__":
    main()
