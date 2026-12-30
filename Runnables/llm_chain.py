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

# Create the prompt template.
prompt = PromptTemplate(
    input_variables=["topic"],
    template="Suggest a catchy blog title about {topic}.",
)

# Create the Groq model.
llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0.7)

# Create the Runnable chain.
chain = prompt | llm | StrOutputParser()

# Deprecated LLMChain equivalent:
# from langchain_classic.chains import LLMChain
# chain = LLMChain(prompt=prompt, llm=llm, output_parser=StrOutputParser())
# output = chain.run({"topic": topic})

# Run the chain with a topic.
topic = input("Enter a topic: ").strip()
output = chain.invoke({"topic": topic})

print("Generated Blog Title:", output)