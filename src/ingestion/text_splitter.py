from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.ingestion.pdf_loader import load_pdf


def split_documents(documents):

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = text_splitter.split_documents(documents)

    return chunks


if __name__ == "__main__":


    documents = load_pdf("data/raw/rag_research.pdf")

    chunks = split_documents(documents)

    print("\n========== CHUNKING RESULTS ==========\n")

    print(f"Total PDF pages: {len(documents)}")
    print(f"Total chunks generated: {len(chunks)}")

    print("\n========== FIRST CHUNK ==========\n")

    print(chunks[0].page_content)

    print("\n========== FIRST CHUNK METADATA ==========\n")

    print(chunks[0].metadata)

    print("\n========== CHUNK SIZE ==========\n")

    print(len(chunks[0].page_content))
