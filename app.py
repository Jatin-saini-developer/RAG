# pyrefly: ignore [missing-import]
from langchain_community.document_loaders import Docx2txtLoader

loader = Docx2txtLoader("data/ZeroDay_Context.docx")

documents = loader.load()

print(type(documents))
print(f"Number of documents: {len(documents)}")

print("\nFirst document:")
print(documents[0])

print("\nMetadata:")
print(documents[0].metadata)

print("\nContent Preview:")
print(documents[0].page_content[:500])