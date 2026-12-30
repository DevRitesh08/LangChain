import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import (
    RunnableBranch,
    RunnablePassthrough,
    RunnableSequence,
)
from langchain_groq import ChatGroq

project_root = Path(__file__).resolve().parents[2]
load_dotenv(project_root / ".env")

if not os.getenv("GROQ_API_KEY"):
    raise RuntimeError("GROQ_API_KEY was not found. Add it to the project .env file.")

prompt1 = PromptTemplate(
    template="Write a detailed report on {topic}.",
    input_variables=["topic"],
)

prompt2 = PromptTemplate(
    template="Summarize the following text:\n{text}",
    input_variables=["text"],
)

model = ChatGroq(model="openai/gpt-oss-120b", temperature=0.7)
parser = StrOutputParser()

# report_gen_chain = RunnableSequence(prompt1, model, parser) => bcoz of the new operator | we can write it like this only for RunnableSequence
report_gen_chain = prompt1 | model | parser

branch_chain = RunnableBranch(
    (lambda report: len(report.split()) > 300,prompt2 | model | parser),
    RunnablePassthrough(),
)

final_chain = RunnableSequence(report_gen_chain, branch_chain)
print(final_chain.invoke({"topic": "Russia vs Ukraine"}))
