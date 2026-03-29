import os
from typing import Dict, List

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from prompts.templates import SYSTEM_PROMPT, USER_PROMPT
from vectorstore.faiss_store import load_faiss_index


class CoursePlannerAgent:
    """Agentic RAG wrapper for course-planning Q&A with citations."""

    def __init__(self, index_dir: str = "vectorstore/index") -> None:
        self.vectorstore = load_faiss_index(index_dir=index_dir)
        self.llm = None
        if os.getenv("OPENAI_API_KEY"):
            self.llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    def _retrieve(self, query: str, k: int = 5) -> List[Document]:
        return self.vectorstore.similarity_search(query, k=k)

    @staticmethod
    def _format_context(docs: List[Document]) -> str:
        rows = []
        for i, doc in enumerate(docs, start=1):
            source = doc.metadata.get("source", "unknown_source")
            chunk_id = doc.metadata.get("chunk_id", "n/a")
            text = doc.page_content.strip().replace("\n", " ")
            rows.append(f"[{i}] source={source}, chunk={chunk_id}\n{text}")
        return "\n\n".join(rows)

    @staticmethod
    def _build_citations(docs: List[Document]) -> List[str]:
        citations: List[str] = []
        for i, doc in enumerate(docs, start=1):
            source = doc.metadata.get("source", "unknown_source")
            chunk_id = doc.metadata.get("chunk_id", "n/a")
            citations.append(f"[{i}] {source} (chunk {chunk_id})")
        return citations

    def answer_query(self, query: str, k: int = 5) -> Dict[str, object]:
        docs = self._retrieve(query=query, k=k)
        context = self._format_context(docs)
        citations = self._build_citations(docs)

        if self.llm is None:
            # Fallback mode keeps system usable even without LLM credentials.
            answer = (
                "Answer:\n"
                "LLM is not configured (missing OPENAI_API_KEY), so a generated answer is unavailable.\n\n"
                "Why:\n"
                "The system retrieved relevant chunks, but cannot synthesize them without an LLM.\n\n"
                "Citations:\n"
                + "\n".join(citations)
                + "\n\n"
                "Clarifying questions:\n"
                "- Do you want me to proceed in retrieval-only mode?\n\n"
                "Assumptions:\n"
                "- OPENAI_API_KEY is currently unset.\n"
            )
            return {"answer": answer, "citations": citations, "documents": docs}

        user_prompt = USER_PROMPT.format(question=query, context=context)
        response = self.llm.invoke(
            [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=user_prompt)]
        )
        return {
            "answer": response.content,
            "citations": citations,
            "documents": docs,
        }
