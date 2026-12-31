from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader('Hands_On_Large_Language_Models.pdf')

docs = loader.load()

print(len(docs))

print(docs[0].page_content)
print(docs[1].metadata)