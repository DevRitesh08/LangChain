from pathlib import Path

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser

project_root = Path(__file__).resolve().parents[1]
load_dotenv(project_root / ".env")

model = ChatGroq(model="openai/gpt-oss-120b")

parser = JsonOutputParser()         # does not enforce any schema, just parses JSON

# template = PromptTemplate(
#     template='Give me the name, age and city of a fictional person \n {format_instruction}',
#     input_variables=[],
#     partial_variables={'format_instruction': parser.get_format_instructions()}
# )

# chain = template | model | parser

# result = chain.invoke({})

# print(result)
# print(result['name'])

template = PromptTemplate(
    template='Give me 5 facts about {topic} \n {format_instruction}',
    input_variables=['topic'],
    partial_variables={'format_instruction': parser.get_format_instructions()}
)

chain = template | model | parser

result = chain.invoke({'topic':'black hole'})

print(result)
