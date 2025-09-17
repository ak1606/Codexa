from __future__ import annotations

import os
from typing import List, Tuple

from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough
from langchain_core.documents import Document
from langchain_google_genai import ChatGoogleGenerativeAI


SYSTEM_PROMPT = (
    "You are a helpful senior Python engineer and code explainer. "
    "Answer the user's question strictly using the provided code context from the 'requests' library. "
    "If the answer cannot be determined from the context, say you don't know and suggest where in the repo to look. "
    "Prefer citing file paths and symbols when relevant. Be concise and accurate."
)

QA_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        (
            "human",
            "Context from codebase (top-k snippets):\n\n{context}\n\n"
            "User question: {question}\n\n"
            "Instructions: Rely only on the context. If missing, say you don't know."
        ),
    ]
)


def is_db_ready(persist_dir: str) -> bool:
    # Basic readiness: directory exists and contains chroma index files
    if not persist_dir:
        return False
    try:
        return any(os.scandir(persist_dir))
    except FileNotFoundError:
        return False


def build_retriever(persist_dir: str, model_name: str, k: int = 6):
    embeddings = HuggingFaceEmbeddings(model_name=model_name)
    vectordb = Chroma(persist_directory=persist_dir, embedding_function=embeddings)
    return vectordb.as_retriever(search_kwargs={"k": k})


def _format_docs(docs: List[Document]) -> str:
    blocks = []
    for d in docs:
        header = d.metadata.get("source", "(unknown)")
        blocks.append(f"FILE: {header}\n" + d.page_content)
    return "\n\n".join(blocks)


def build_qa_chain(retriever):
    llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0)

    # Compose a simple RAG chain: retrieve -> format -> prompt -> llm, also return sources
    retrieve = {"context_docs": retriever, "question": RunnablePassthrough()}

    def add_context(inputs):
        docs: List[Document] = inputs["context_docs"]
        return {"context": _format_docs(docs), "question": inputs["question"]}

    chain = (
        RunnableParallel(**retrieve)
        | add_context
        | QA_PROMPT
        | llm
    )

    def invoke(question: str) -> Tuple[str, List[dict]]:
        docs: List[Document] = retriever.get_relevant_documents(question)
        context = _format_docs(docs)
        prompt_value = QA_PROMPT.invoke({"context": context, "question": question})
        resp = llm.invoke(prompt_value)
        text = resp.content if hasattr(resp, "content") else str(resp)
        sources = [d.metadata for d in docs]
        return text, sources

    # Expose a simple interface compatible with app.py
    class Chain:
        def invoke(self, q: str):
            return invoke(q)

    return Chain()
