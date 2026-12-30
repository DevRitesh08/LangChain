import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import (
    RunnableLambda,
    RunnableParallel,
    RunnablePassthrough,
    RunnableSequence,
)
from langchain_groq import ChatGroq

project_root = Path(__file__).resolve().parents[2]
load_dotenv(project_root / ".env")

if not os.getenv("GROQ_API_KEY"):
    raise RuntimeError("GROQ_API_KEY was not found. Add it to the project .env file.")


def word_count(text: str) -> int:
    return len(text.split())


prompt = PromptTemplate(
    template="Write a joke about {topic}.",
    input_variables=["topic"],
)

model = ChatGroq(model="openai/gpt-oss-120b")
parser = StrOutputParser()
joke_gen_chain = RunnableSequence(prompt, model, parser)

parallel_chain = RunnableParallel(
    {
        "joke": RunnablePassthrough(),
        "word_count": RunnableLambda(word_count),
    }
)

final_chain = RunnableSequence(joke_gen_chain, parallel_chain)
result = final_chain.invoke({"topic": "AI"})

final_result = f"{result['joke']}\nWord count: {result['word_count']}"
print(final_result)
