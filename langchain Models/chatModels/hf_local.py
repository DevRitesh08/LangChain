from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
import os

# os. environ[ 'HF_HOME' ] = 'D: /huggingface_cache'
llm = HuggingFacePipeline.from_model_id(
    model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task="text-generation",
    device=0,
    pipeline_kwargs={"temperature": 0.2, "max_new_tokens": 1024},
)

model = ChatHuggingFace(llm = llm)

result = model.invoke("Write a poem about the beauty of nature.")

if result.text:
    print(result.text)
else:
    print("HuggingFace returned no text.")