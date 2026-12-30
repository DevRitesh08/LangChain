import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda, RunnableSequence
from langchain_groq import ChatGroq

project_root = Path(__file__).resolve().parents[2]
load_dotenv(project_root / ".env")

if not os.getenv("GROQ_API_KEY"):
    raise RuntimeError("GROQ_API_KEY was not found. Add it to the project .env file.")

prompt1 = PromptTemplate(
    template="Write a joke about {topic}.",
    input_variables=["topic"],
)

model = ChatGroq(model="openai/gpt-oss-120b", temperature=0.7)
parser = StrOutputParser()

prompt2 = PromptTemplate(
    template="Explain the following joke: {text}",
    input_variables=["text"],
)

chain = RunnableSequence(
    prompt1,
    model,
    parser,
    RunnableLambda(lambda joke: {"text": joke}),
    prompt2,
    model,
    parser,
)

print(chain.invoke({"topic": "ann"}))
