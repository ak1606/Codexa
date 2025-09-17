import os
from pathlib import Path
from urllib.parse import urlparse
import re
import streamlit as st
from dotenv import load_dotenv

from src.ingest import ingest_repository, DEFAULT_EMBEDDING_MODEL, DEFAULT_REPO_URL, DEFAULT_PERSIST_DIR, DEFAULT_REPO_DIR
from src.qa import build_qa_chain, build_retriever, is_db_ready


st.set_page_config(page_title="GitHub Repo Code Explainer", page_icon="📚", layout="wide")
load_dotenv()  # Load GOOGLE_API_KEY and other variables from .env if present


def ensure_dirs():
    Path("data").mkdir(exist_ok=True)
    Path(DEFAULT_PERSIST_DIR).mkdir(parents=True, exist_ok=True)
    Path(DEFAULT_REPO_DIR).mkdir(parents=True, exist_ok=True)


def derive_paths_from_url(repo_url: str):
    """Derive repo clone dir and chroma persist dir from a GitHub URL.
    data/<owner>__<repo> for the clone; data/chroma_<owner>__<repo> for vector store.
    Fallback to defaults for invalid URLs.
    """
    try:
        parsed = urlparse(repo_url)
        path = parsed.path.strip("/")
        # Expect format owner/repo(.git)
        m = re.match(r"([^/]+)/([^/]+)(?:\.git)?$", path)
        if not m:
            raise ValueError
        owner, repo = m.group(1), m.group(2)
        slug = f"{owner}__{repo}"
        repo_dir = f"data/{slug}"
        persist_dir = f"data/chroma_{slug}"
        return repo_dir, persist_dir
    except Exception:
        return DEFAULT_REPO_DIR, DEFAULT_PERSIST_DIR


def ui_header():
    st.title("📚 GitHub Open Source Repo Code Explainer")
    st.caption("Ask questions about any public GitHub repository's codebase. Default: 'psf/requests'.")
    st.info(
        "This app answers questions using a local knowledge base built from a GitHub repo (default: 'requests').\n\n"
        "Your questions are answered by a Retrieval-Augmented Generation (RAG) pipeline using ChromaDB for retrieval and Google Gemini for generation."
    )


def ui_api_key_warning():
    if not os.getenv("GOOGLE_API_KEY"):
        st.warning(
            "GOOGLE_API_KEY is not set. Set it in your environment to enable Gemini responses.\n"
            "In PowerShell: $env:GOOGLE_API_KEY=\"YOUR_KEY\""
        )


def ui_ingestion_controls():
    st.subheader("🧠 Knowledge base setup")
    default_url = DEFAULT_REPO_URL
    repo_url = st.text_input("GitHub repo URL", value=default_url, placeholder="https://github.com/<owner>/<repo>.git")
    repo_dir, persist_dir = derive_paths_from_url(repo_url)

    col1, col2, col3 = st.columns([2, 2, 3])
    with col1:
        st.write("Vector DB directory:")
        st.code(str(Path(persist_dir).resolve()))
    with col2:
        st.write("Repo clone path:")
        st.code(str(Path(repo_dir).resolve()))
    with col3:
        st.write("Embedding model:")
        st.code(DEFAULT_EMBEDDING_MODEL)

    if not is_db_ready(persist_dir):
        if st.button("Build knowledge base", type="primary"):
            with st.spinner("Cloning repo, chunking code, creating embeddings, and persisting to ChromaDB... this may take a few minutes the first time."):
                ensure_dirs()
                ok, msg = ingest_repository(
                    repo_url=repo_url or DEFAULT_REPO_URL,
                    repo_dir=repo_dir,
                    chroma_persist_dir=persist_dir,
                    embedding_model_name=DEFAULT_EMBEDDING_MODEL,
                )
            if ok:
                st.success("Knowledge base is ready!")
            else:
                st.error(f"Ingestion failed: {msg}")
    else:
        st.success("Knowledge base is ready. You can start asking questions.")

    # Keep current selection in session for QA step
    st.session_state["repo_url"] = repo_url
    st.session_state["repo_dir"] = repo_dir
    st.session_state["persist_dir"] = persist_dir


def ui_qa_section():
    current_persist = st.session_state.get("persist_dir", DEFAULT_PERSIST_DIR)
    st.subheader("Ask a question about the selected codebase")
    question = st.text_input(
        "Your question",
        placeholder="e.g., What does the Session class do? How are HTTP headers handled?",
    )

    disabled = not is_db_ready(current_persist) or not os.getenv("GOOGLE_API_KEY")
    ask = st.button("Ask", disabled=disabled)

    if disabled:
        st.caption("Enablement tip: Ensure the knowledge base is built and GOOGLE_API_KEY is set.")

    if ask and question.strip():
        with st.spinner("Retrieving context and asking Gemini..."):
            retriever = build_retriever(current_persist, DEFAULT_EMBEDDING_MODEL)
            chain = build_qa_chain(retriever)
            try:
                answer, sources = chain.invoke(question)
            except Exception as e:
                st.error(f"Error during Q&A: {e}")
                return

        st.markdown("### Answer")
        st.write(answer)

        if sources:
            st.markdown("### Sources")
            for i, s in enumerate(sources, 1):
                path = s.get("source") or s.get("path") or "(unknown)"
                meta_extra = s.get("symbol") or s.get("name")
                label = f"{path}"
                if meta_extra:
                    label += f" — {meta_extra}"
                st.write(f"{i}. {label}")


def main():
    ensure_dirs()
    ui_header()
    ui_api_key_warning()
    ui_ingestion_controls()
    ui_qa_section()


if __name__ == "__main__":
    main()
