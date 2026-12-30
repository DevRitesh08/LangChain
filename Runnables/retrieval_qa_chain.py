import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import (
    create_stuff_documents_chain,
)
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

project_root = Path(__file__).resolve().parents[1]
load_dotenv(project_root / ".env")

if not os.getenv("GROQ_API_KEY"):
    raise RuntimeError("GROQ_API_KEY was not found. Add it to the project .env file.")

# Load the document.
document_path = project_root / "docs.txt"
document = Document(
    page_content=document_path.read_text(encoding="utf-8"),
    metadata={"source": str(document_path)},
)

# Split the text into smaller chunks.
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
)
docs = text_splitter.split_documents([document])

# Convert text into embeddings and store it in a vector store.
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
vectorstore = InMemoryVectorStore(embeddings)
vectorstore.add_documents(docs)

# Create a retriever.
retriever = vectorstore.as_retriever()

# Initialize the Groq LLM.
llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0.7)

# Create the retrieval QA chain.
prompt = ChatPromptTemplate.from_template(
    "Answer the question using the context below. If the answer is not in "
    "the context, say you do not know.\n\n"
    "Context:\n{context}\n\n"
    "Question: {input}"
)
document_chain = create_stuff_documents_chain(llm, prompt)
qa_chain = create_retrieval_chain(retriever, document_chain)

# Ask a question.
query = "What are the key takeaways from the document?"
result = qa_chain.invoke({"input": query})

print("Answer:", result["answer"])
