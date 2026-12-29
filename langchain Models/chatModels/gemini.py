from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

model = ChatGoogleGenerativeAI(model="gemini-3.8-flash")

result = model.invoke("Write a poem about the beauty of nature.")

if result.text:
    print(result.text)
else:
    print("Gemini returned no text.")