import streamlit as st
import httpx

from api_client import LegalRAGClient

st.set_page_config(page_title="LegalRAG", page_icon="⚖️", layout="wide")


@st.cache_resource
def get_api_client():
    return LegalRAGClient()


client = get_api_client()


# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []


# Sidebar
with st.sidebar:

    st.title("⚖️ LegalRAG")

    st.subheader("System Status")

    if client.health_check():
        st.success("Backend Online")
    else:
        st.error("Backend Offline")

    st.divider()

    st.subheader("Technology Stack")

    st.markdown("""
    - FastAPI
    - LangChain
    - Docling
    - Qdrant
    - Hybrid Search
    - Cross-Encoder Reranking
    - Redis
    - Langfuse
    """)

    st.divider()

    if st.button("Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# Main content
st.title("Legal Document Assistant")

st.caption(
    "AI-powered document retrieval with " "grounded answers and source citations."
)


def render_answer(response):

    if response.get("is_answerable"):
        st.markdown(response["answer"])
    else:
        st.warning(response["answer"])

    citations = response.get("citations", [])

    if citations:

        with st.expander(f"Sources ({len(citations)})"):

            for citation in citations:

                pages = ", ".join(str(page) for page in citation.get("pages", []))

                st.write("Document:", citation.get("source"))

                st.write("Section:", citation.get("section"))

                st.write("Pages:", pages)

                st.divider()

    latency = response.get("latency_ms")

    if latency is not None:
        st.caption(f"Response time: {latency / 1000:.2f} seconds")


# Render existing chat history
for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        if message["role"] == "user":
            st.markdown(message["content"])

        else:
            render_answer(message["response"])


# Accept new question
question = st.chat_input("Ask a question about your documents...", max_chars=2000)


if question:

    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        final_response = None
        completed = False

        status = st.status("Processing your question...", expanded=True)

        try:

            for event in client.ask_stream(question):

                event_type = event["event"]
                data = event["data"]

                if event_type == "status":

                    status.write(data.get("message", "Processing..."))

                elif event_type == "answer":

                    final_response = data

                elif event_type == "error":

                    raise RuntimeError(
                        data.get("message", "Unable to process question")
                    )

                elif event_type == "done":

                    completed = data.get("success", False)

            if not completed or final_response is None:
                raise RuntimeError("Incomplete response from backend")

            status.update(label="Completed", state="complete", expanded=False)

            render_answer(final_response)

            st.session_state.messages.append(
                {"role": "assistant", "response": final_response}
            )

        except httpx.HTTPStatusError as exc:

            status.update(label="Request failed", state="error")

            if exc.response.status_code == 429:

                retry_after = exc.response.headers.get("Retry-After", "60")

                st.warning(
                    f"Rate limit exceeded. " f"Try again after {retry_after} seconds."
                )

            else:
                st.error(f"Backend returned HTTP " f"{exc.response.status_code}")

        except httpx.TimeoutException:

            status.update(label="Request timed out", state="error")

            st.error("The backend took too long to respond.")

        except httpx.RequestError:

            status.update(label="Connection failed", state="error")

            st.error("Unable to connect to the backend.")

        except (RuntimeError, ValueError):

            status.update(label="Processing failed", state="error")

            st.error("Unable to complete your request.")
