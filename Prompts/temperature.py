from pathlib import Path

from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

project_root = Path(__file__).resolve().parents[1]
load_dotenv(project_root / ".env")

model = ChatGoogleGenerativeAI(model="gemini-3.8-flash", temperature=1.5)

result = model.invoke("Write a 5 line poem on cricket")

print(result.content)