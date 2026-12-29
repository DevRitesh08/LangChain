from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv

load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task="text-generation"
)

model = ChatHuggingFace(llm=llm)

# model = ChatHuggingFace (llm=HuggingFaceEndpoint(repo_id="mistralai/Mistral-7B-v0.1", task="text-generation"))

result = model.invoke("Write a poem about the beauty of nature.")

if result.text:
    print(result.text)
else:
    print("HuggingFace returned no text.")