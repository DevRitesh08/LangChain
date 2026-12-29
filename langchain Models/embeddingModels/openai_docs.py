from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

embedding = OpenAIEmbeddings(model='text-embedding-3-large', dimensions=32)

docs = [
    "The sun sets over the mountains, painting the sky with hues of orange and pink.",
    "A gentle breeze rustles the leaves, carrying the scent of blooming flowers.",
    "The river flows gracefully, reflecting the golden light of the setting sun.",
    "Birds chirp melodiously, creating a symphony of nature's sounds.",
    "The stars twinkle in the night sky, a reminder of the vastness of the universe.",
    "A deer grazes peacefully in the meadow, undisturbed by the world around it.",
    "The ocean waves crash against the shore, a rhythmic dance of power and beauty."
]

embedding_vectors = embedding.embed_documents(docs)

print(embedding_vectors)