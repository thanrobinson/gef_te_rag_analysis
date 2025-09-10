# create_db.py
import os
import json
import hashlib
import shutil
import re
from typing import List, Dict, Optional


# LangChain imports
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document

from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from dotenv import load_dotenv

# Load env (OPENAI_API_KEY)
load_dotenv()

CHROMA_PATH = "chroma"
DATA_PATH = "data/test_evals"

# ---------------------------
# Helpers
# ---------------------------


def file_doc_id(path: str) -> str:
    """Stable ID per PDF file."""
    return hashlib.sha1(path.encode("utf-8")).hexdigest()[:12]


PROJECT_META_REGEX = {
    "project_id": re.compile(
        r"(?:GEF\s*ID|Project\s*ID|UNDP\s*PIMS|PIF\s*ID)\s*[:\-]?\s*([A-Z]*\d{3,10})",
        re.I,
    ),
    "project_title": re.compile(r"(?:Project\s*Title|Title)\s*[:\-]\s*(.+)", re.I),
    "start_year": re.compile(r"(?:Start\s*(?:Year|Date))\s*[:\-]?\s*(\d{4})", re.I),
    "end_year": re.compile(r"(?:End\s*(?:Year|Date))\s*[:\-]?\s*(\d{4})", re.I),
}


PROJECT_ID_RX = re.compile(
    r"""(?ix)
    (?:\bGEF\s*ID\b|
       \bProject\s*ID\b|
       \bUNDP\s*PIMS\b|
       \bPIF\s*ID\b|
       \bProject\s*(?:Number|Code)\b)
    \s*[:\-]?\s*
    ([A-Z]{0,4}\d{3,12})
    """
)

# Capture a single-line title/name to end of line (avoid greedy multiline)
PROJECT_TITLE_RX = re.compile(
    r"""(?ix)
    (?:\bProject\s*(?:Title|Name)\b|\bTitle\b|\bName\b)
    \s*[:\-]\s*
    ([^\n]{3,200})
    """
)

# Flexible date token (YYYY, YYYY-MM-DD, DD Mon YYYY, Mon DD, YYYY, etc.)
DATE_TOKEN_RX = r"""
    (?:
        \d{4}[-/]\d{1,2}[-/]\d{1,2} |          # 2021-03-15 or 2021/03/15
        \d{1,2}\s+\w+\s+\d{4} |                # 15 March 2021
        \w+\s+\d{1,2},?\s+\d{4} |              # March 15, 2021
        \d{4}                                  # 2021
    )
"""

# Start date line can include "Effective", "Effectiveness", etc.
START_RX = re.compile(
    rf"""(?isx)
    \bStart(?:\s*(?:Year|Date))?
    [\s:–\-]*                                   # separators
    (?:Effective(?:ness)?(?:\s*Date)?\s*[:\-]?\s*)?
    ([^\n]{{0,80}}?{DATE_TOKEN_RX})
    """
)

# End/close/completion variants
END_RX = re.compile(
    rf"""(?isx)
    \b(?:End|Closing|Close|Completion)(?:\s*(?:Year|Date))?
    [\s:–\-]*                                   # separators
    (?:Actual\s*(?:Close|Closing)\s*[:\-]?\s*)?
    ([^\n]{{0,80}}?{DATE_TOKEN_RX})
    """
)

YEAR_RX = re.compile(r"\b(19[5-9]\d|20\d{2}|21\d{2})\b")


def pick_year(date_str: str) -> Optional[int]:
    """Extract a plausible 4-digit year from a date-ish string."""
    if not date_str:
        return None
    m = YEAR_RX.search(date_str)
    if m:
        try:
            return int(m.group(1))
        except Exception:
            return None
    return None


def regex_project_meta(text: str) -> Dict:
    """
    Try to parse project_id, project_title, start_year, end_year from free text.
    Looks across the first pages; resilient to varied labels.
    """
    meta = {
        "project_title": None,
        "project_id": None,
        "start_year": None,
        "end_year": None,
    }

    # ID
    m = PROJECT_ID_RX.search(text)
    if m:
        meta["project_id"] = m.group(1).strip()

    # Title/Name — prefer “Project Title/Name” over generic Title/Name if both appear
    titles = list(PROJECT_TITLE_RX.finditer(text))
    if titles:
        # Heuristic: take the first occurrence (usually near the top)
        cand = titles[0].group(1).strip()
        # Trim trailing label clutter
        cand = re.sub(r"\s{2,}", " ", cand)
        meta["project_title"] = cand

    # Start date
    ms = START_RX.search(text)
    if ms:
        meta["start_year"] = pick_year(ms.group(1))

    # End date
    me = END_RX.search(text)
    if me:
        meta["end_year"] = pick_year(me.group(1))

    return meta


EXTRACT_SYSTEM = """You extract project metadata from GEF Terminal Evaluation text.
Return ONLY JSON with keys: project_title, project_id, start_year, end_year.
Use null if unknown. Years should be 4-digit integers if present.
Example: {"project_title": "...", "project_id": "GEF1234", "start_year": 2016, "end_year": 2022}"""


def llm_project_meta(text: str) -> Dict:
    """Fallback to LLM if regex fails to get anything useful."""
    try:
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        resp = llm.invoke(
            [
                {"role": "system", "content": EXTRACT_SYSTEM},
                {"role": "user", "content": f"Text:\n{text}\n\nReturn JSON only."},
            ]
        )
        data = json.loads(resp.content)
        # basic sanity
        for k in ("project_title", "project_id"):
            if k not in data:
                data[k] = None
        for y in ("start_year", "end_year"):
            v = data.get(y, None)
            if isinstance(v, str) and v.isdigit():
                data[y] = int(v)
        return data
    except Exception:
        return {
            "project_title": None,
            "project_id": None,
            "start_year": None,
            "end_year": None,
        }


def merge_meta(a: Dict, b: Dict) -> Dict:
    """Prefer a, fill missing from b."""
    out = dict(a)
    for k, v in b.items():
        if out.get(k) in (None, "", 0) and v not in (None, "", 0):
            out[k] = v
    return out


# ---------------------------
# Pipeline
# ---------------------------


def load_documents() -> List[Document]:
    """
    Load PDFs as per-page Documents so each doc has metadata["page"] and ["source"].
    """
    loader = DirectoryLoader(
        DATA_PATH,
        glob="*.pdf",
        loader_cls=PyPDFLoader,  # <— gives page-level docs with metadata.page
        show_progress=True,
    )
    docs = loader.load()
    return docs


def extract_project_metadata_by_file(page_docs: List[Document]) -> Dict[str, Dict]:
    """
    For each PDF (source path), look at the first few pages to extract project metadata.
    Returns: {source_path: {project_title, project_id, start_year, end_year, doc_id}}
    """
    grouped: Dict[str, List[Document]] = {}
    for d in page_docs:
        grouped.setdefault(d.metadata.get("source"), []).append(d)

    results: Dict[str, Dict] = {}
    for src, docs in grouped.items():
        # sort by page
        docs_sorted = sorted(docs, key=lambda d: d.metadata.get("page", 0))
        # concatenate first N pages (often cover/front matter)
        N = min(5, len(docs_sorted))
        head_text = "\n\n".join([d.page_content for d in docs_sorted[:N]])

        rx = regex_project_meta(head_text)
        if not any(v for v in rx.values()):  # if regex found nothing
            llm_meta = llm_project_meta(head_text)  # your existing LLM fallback
        else:
            llm_meta = {}
        meta = merge_meta(rx, llm_meta)  # prefer regex, fill gaps from LLM

        meta["doc_id"] = file_doc_id(src)
        meta["source_basename"] = os.path.basename(src)
        results[src] = meta
    return results


def split_and_enrich(
    page_docs: List[Document], file_meta: Dict[str, Dict]
) -> List[Document]:
    """
    Split with recursion; carry forward page + file-level meta to each chunk.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,
        chunk_overlap=500,
        length_function=len,
        add_start_index=True,
    )
    chunks = splitter.split_documents(page_docs)

    # attach enriched metadata
    enriched = []
    for ch in chunks:
        src = ch.metadata.get("source")
        page = ch.metadata.get("page", None)
        meta = dict(ch.metadata)
        if src in file_meta:
            meta.update(
                file_meta[src]
            )  # project_title, project_id, years, doc_id, source_basename
        # Keep page + start index for better provenance
        ch.metadata = meta | {
            "page": page,
            "chunk_start": ch.metadata.get("start_index", None),
        }
        enriched.append(ch)
    return enriched


def save_to_chroma(chunks: List[Document]):
    if os.path.exists(CHROMA_PATH):
        shutil.rmtree(CHROMA_PATH)

    # db = Chroma.from_documents(
    #     chunks, OpenAIEmbeddings(), persist_directory=CHROMA_PATH
    # )
    print(f"Saved {len(chunks)} chunks to {CHROMA_PATH}.")


def main():
    page_docs = load_documents()
    print(f"Loaded {len(page_docs)} page-docs from PDFs.")

    file_meta = extract_project_metadata_by_file(page_docs)
    # (Optional) quick sanity print for one file:
    print(next(iter(file_meta.items())))

    chunks = split_and_enrich(page_docs, file_meta)
    print(f"Split into {len(chunks)} chunks. Example metadata:\n{chunks[0].metadata}")

    save_to_chroma(chunks)


if __name__ == "__main__":
    main()
