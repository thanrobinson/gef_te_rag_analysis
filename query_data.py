import argparse
import os
from dotenv import load_dotenv

from langchain_chroma import Chroma  # updated import
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.prompts import ChatPromptTemplate

load_dotenv()

CHROMA_PATH = "chroma"

PROMPT_TEMPLATE = """
Answer the question based only on the following context:

{context}

---

Answer the question based on the above context: {question}
"""


def pack_context(docs, max_chars=6000):
    out, used = [], 0
    for d in docs:
        chunk = d.page_content
        if used + len(chunk) + 5 > max_chars:
            break
        out.append(chunk)
        used += len(chunk) + 5
    return "\n\n---\n\n".join(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("query_text", type=str, help="The query text.")
    parser.add_argument(
        "--doc",
        type=str,
        default=None,
        help="Optional: restrict search to a single document (e.g. filename, project_id).",
    )
    args = parser.parse_args()
    query_text = args.query_text
    doc_filter = args.doc
    # Prepare the DB.
    embedding_function = OpenAIEmbeddings()
    db = Chroma(persist_directory=CHROMA_PATH, embedding_function=embedding_function)
    # Build filter if a document is specified
    search_kwargs = {}
    if doc_filter:
        # you can filter by whatever field you indexed in metadata
        search_kwargs["filter"] = {
            # Option 1: by project_id
            # "project_id": doc_filter
            # Option 2: by filename (basename only)
            "source_basename": {"$eq": doc_filter}
        }

    # Diversity-aware retrieval (MMR)
    results_docs = db.max_marginal_relevance_search(
        query_text,
        k=100,  # final kept
        fetch_k=300,  # candidate pool
        lambda_mult=0.4,
        **search_kwargs,
    )

    if not results_docs:
        print("Unable to find matching results.")
        return

    # Build context from the docs
    context_text = pack_context(results_docs, max_chars=6000)

    # Compose messages & call model
    prompt_template = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    messages = prompt_template.format_messages(
        context=context_text, question=query_text
    )

    model = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    response = model.invoke(messages)
    response_text = response.content

    # ---- Rich provenance for sources ----
    sources = []
    for d in results_docs:
        md = d.metadata or {}
        sources.append(
            {
                "project_title": md.get("project_title", "Unknown Project"),
                "project_id": md.get("project_id", "N/A"),
                "file": md.get("source_basename", md.get("source", "unknown")),
                "page": md.get("page", "?"),
                "snippet": d.page_content[:200].replace("\n", " ") + "…",
            }
        )

    # Optional: de-duplicate identical (file,page) pairs while preserving order
    seen = set()
    deduped = []
    for s in sources:
        key = (s["file"], s["page"])
        if key not in seen:
            seen.add(key)
            deduped.append(s)

    # Pretty-print
    print("Response:\n" + response_text + "\n")
    print("Sources:")
    for s in deduped:
        proj = s["project_title"]
        pid = s["project_id"]
        file_ = s["file"]
        page = s["page"]
        snip = s["snippet"]
        print(f"- {proj} (ID: {pid}) [{file_}, page {page}] → {snip}")


if __name__ == "__main__":
    main()
