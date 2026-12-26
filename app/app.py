"""Phase 9: Streamlit chat interface for the RAG pipeline."""
import sys
from pathlib import Path
import sentence_transformers  # load PyTorch before FAISS
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rag"))
from pipeline import RAGPipeline

TECHNOLOGIES = {"All": None, "Python": "python", "Java": "java",
                "React": "react", "Spring Boot": "spring_boot"}


@st.cache_resource(show_spinner="Loading models and index...")
def load_pipeline():
    return RAGPipeline()  # built once, then reused on every rerun


def show(message):
    with st.chat_message(message["role"]):
        st.markdown(message["text"])
        if message.get("sources"):
            st.markdown("**Sources**")
            for s in message["sources"]:
                st.markdown(f"[{s['number']}] [{s['section'] or s['title']}]"
                            f"({s['url']})")
        if message.get("contexts"):
            with st.expander("Retrieved passages"):
                for i, text in enumerate(message["contexts"], start=1):
                    st.caption(f"Passage {i}")
                    st.text(text)


st.title("Technical Documentation Assistant")
choice = st.sidebar.selectbox("Technology", list(TECHNOLOGIES))
if st.sidebar.button("Clear history"):
    st.session_state.history = []
st.sidebar.caption("Each question is answered on its own, "
                   "so include the full context.")

history = st.session_state.setdefault("history", [])
for message in history:
    show(message)

question = st.chat_input("Ask about Python, Java, React or Spring Boot")
if question:
    history.append({"role": "user", "text": question})
    show(history[-1])
    try:
        with st.spinner("Searching the documentation..."):
            result = load_pipeline().ask(question, TECHNOLOGIES[choice])
        reply = {"role": "assistant", "text": result["answer"],
                 "sources": result["sources"], "contexts": result["contexts"]}
    except Exception as error:  # for example, a Groq rate limit
        reply = {"role": "assistant", "text": f"Request failed: {error}"}
    history.append(reply)
    show(reply)