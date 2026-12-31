import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import WebBaseLoader
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq

project_root = Path(__file__).resolve().parents[2]
load_dotenv(project_root / ".env")

if not os.getenv("GROQ_API_KEY"):
    raise RuntimeError("GROQ_API_KEY was not found. Add it to the project .env file.")

prompt = PromptTemplate(
    template="Answer the question using the following text:\n\n{text}\n\nQuestion: {question}",
    input_variables=["question", "text"],
)

url = (
    "https://www.flipkart.com/apple-macbook-air-m2-16-gb-256-gb-ssd-macos-"
    "sequoia-mc7x4hn-a/p/itmdc5308fa78421"
)
loader = WebBaseLoader(url)
docs = loader.load()

model = ChatGroq(model="openai/gpt-oss-120b")
chain = prompt | model | StrOutputParser()

print(
    chain.invoke(
        {
            "question": "What product is being described?",
            "text": docs[0].page_content,
        }
    )
)
