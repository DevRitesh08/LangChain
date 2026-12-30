import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq

project_root = Path(__file__).resolve().parents[1]
load_dotenv(project_root / ".env")

if not os.getenv("GROQ_API_KEY"):
    raise RuntimeError("GROQ_API_KEY was not found. Add it to the project .env file.")

prompt = PromptTemplate(
    input_variables=["topic"],
    template="Suggest a catchy blog title about {topic}.",
)
model = ChatGroq(model="openai/gpt-oss-120b", temperature=0.7)
chain = prompt | model | StrOutputParser()

topic = input("Enter a topic: ").strip()
blog_title = chain.invoke({"topic": topic})

print("Generated Blog Title:", blog_title)
