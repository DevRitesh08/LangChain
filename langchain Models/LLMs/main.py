from langchain_openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

llm = OpenAI(model='gpt-4', temperature=0.9, max_tokens=1000)

result = llm.invoke("What is the capital of India?")

print(result)