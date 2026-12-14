import os

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document


def load_pdf(file_path: str):

    loader = PyPDFLoader(file_path)

    documents = loader.load()

    print(f"Total pages loaded: {len(documents)}")

    return documents


def load_document(file_path: str):
    """Load a PDF, TXT, or Markdown file into LangChain Document objects."""
    ext = os.path.splitext(file_path)[1].lower()
    file_name = os.path.basename(file_path)

    if ext == ".pdf":
        documents = load_pdf(file_path)
    elif ext in {".txt", ".md"}:
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            text = f.read().strip()
        documents = (
            [
                Document(
                    page_content=text,
                    metadata={"source": file_path, "page": 0},
                )
            ]
            if text
            else []
        )
    else:
        raise ValueError(f"Unsupported file type: {ext}. Please upload PDF, TXT, or MD files.")

    for doc in documents:
        doc.metadata["file_name"] = file_name

    return documents


if __name__ == "__main__":

    documents = load_pdf("data/raw/rag_research.pdf")

    print("\n========== FIRST PAGE ==========\n")

    print(documents[0].page_content)

    print("\n========== METADATA ==========\n")

    print(documents[0].metadata)
