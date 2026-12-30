from pathlib import Path

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

project_root = Path(__file__).resolve().parents[1]
load_dotenv(project_root / ".env")

pdf_path = project_root / "docs.pdf"

# Load the PDF
reader = PdfReader(str(pdf_path))
documents = [
    Document(
        page_content=page_text,
        metadata={"source": str(pdf_path), "page": page_number},
    )
    for page_number, page in enumerate(reader.pages, start=1)
    if (page_text := (page.extract_text() or "").strip())
]
if not documents:
    raise ValueError("No extractable text found in the PDF.")

# Split the document into smaller chunks
text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
docs = text_splitter.split_documents(documents)

# Convert text into embeddings and store it
embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
vectorstore = InMemoryVectorStore(embedding)
vectorstore.add_documents(docs)

# Create a retriever (fetches relevant documents)
retriever = vectorstore.as_retriever()

# Manually retrieve relevant documents
query = "What are the key takeaways from the document?"
retrieved_docs = retriever.invoke(query)

# Combine retrieved text into a single prompt
retrieved_text = "\n".join(doc.page_content for doc in retrieved_docs)

# Initialize the LLM
llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0.7)

# Manually pass retrieved text to the LLM
prompt = (
    f"Based on the following text, answer the question: {query}\n\n"
    f"{retrieved_text}"
)
answer = llm.invoke(prompt)

# Print the output
print("Answer:", answer.content)
