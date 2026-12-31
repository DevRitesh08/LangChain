import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq

project_root = Path(__file__).resolve().parents[2]
load_dotenv(project_root / ".env")

if not os.getenv("GROQ_API_KEY"):
    raise RuntimeError("GROQ_API_KEY was not found. Add it to the project .env file.")

prompt = PromptTemplate(
    template="Write a summary for the following poem:\n{poem}",
    input_variables=["poem"],
)

loader = TextLoader(
    str(Path(__file__).resolve().with_name("cricket.txt")),
    encoding="utf-8",
)
docs = loader.load()

print(type(docs))
print(len(docs))
print(docs[0].page_content)
print(docs[0].metadata)

model = ChatGroq(model="openai/gpt-oss-120b")
chain = prompt | model | StrOutputParser()

print(chain.invoke({"poem": docs[0].page_content}))
