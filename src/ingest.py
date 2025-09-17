from __future__ import annotations

import os
from pathlib import Path
from typing import List, Tuple

from git import Repo, InvalidGitRepositoryError

from langchain_community.document_loaders import TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import PythonCodeTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings


DEFAULT_REPO_URL = "https://github.com/psf/requests.git"
DEFAULT_REPO_DIR = "data/requests_repo"
DEFAULT_PERSIST_DIR = "data/chroma_db_requests"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def clone_or_update_repo(repo_url: str, repo_dir: str) -> Tuple[bool, str]:
    repo_path = Path(repo_dir)
    if repo_path.exists():
        # Try to fetch latest changes
        try:
            repo = Repo(str(repo_path))
            repo.git.fetch("origin")
            # Keep it simple: reset to origin/master or origin/main if exists
            for branch in ["main", "master"]:
                try:
                    repo.git.checkout(branch)
                    repo.git.reset("--hard", f"origin/{branch}")
                    return True, "updated"
                except Exception:
                    continue
            return True, "fetched"
        except InvalidGitRepositoryError:
            # Remove and reclone if directory exists but not a git repo
            for p in sorted(repo_path.glob("**/*"), reverse=True):
                try:
                    if p.is_file():
                        p.unlink()
                    else:
                        p.rmdir()
                except Exception:
                    pass
            repo_path.rmdir()
    # Fresh clone
    repo_path.parent.mkdir(parents=True, exist_ok=True)
    Repo.clone_from(repo_url, str(repo_path))
    return True, "cloned"


def load_python_files(repo_dir: str) -> List[Document]:
    docs: List[Document] = []
    repo_path = Path(repo_dir)
    for path in repo_path.rglob("*.py"):
        try:
            loader = TextLoader(str(path), encoding="utf-8")
            loaded = loader.load()
            # Attach source path metadata
            for d in loaded:
                d.metadata["source"] = str(path)
            docs.extend(loaded)
        except Exception:
            # Skip unreadable files but continue
            continue
    return docs


def split_documents(docs: List[Document]) -> List[Document]:
    splitter = PythonCodeTextSplitter(chunk_size=800, chunk_overlap=80)
    return splitter.split_documents(docs)


def build_embeddings(model_name: str) -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(model_name=model_name)


def persist_to_chroma(
    chunks: List[Document],
    embeddings: HuggingFaceEmbeddings,
    persist_dir: str,
) -> Chroma:
    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_dir,
    )
    vectordb.persist()
    return vectordb


def ingest_repository(
    repo_url: str = DEFAULT_REPO_URL,
    repo_dir: str = DEFAULT_REPO_DIR,
    chroma_persist_dir: str = DEFAULT_PERSIST_DIR,
    embedding_model_name: str = DEFAULT_EMBEDDING_MODEL,
) -> Tuple[bool, str]:
    """One-time ingestion for the demo knowledge base (requests repo).

    Returns (ok, message)
    """
    try:
        clone_or_update_repo(repo_url, repo_dir)
        docs = load_python_files(repo_dir)
        if not docs:
            return False, "No Python files found to ingest."
        chunks = split_documents(docs)
        embeddings = build_embeddings(embedding_model_name)
        persist_to_chroma(chunks, embeddings, chroma_persist_dir)
        return True, f"Ingested {len(chunks)} chunks into Chroma at {chroma_persist_dir}."
    except Exception as e:
        return False, str(e)
