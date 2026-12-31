from pathlib import Path

from langchain_community.document_loaders import CSVLoader

csv_path = Path(__file__).resolve().with_name("Social_Network_Ads.csv")
loader = CSVLoader(file_path=str(csv_path))

docs = loader.load()

print(len(docs))
print(docs[0])