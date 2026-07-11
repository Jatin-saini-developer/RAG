
# pyrefly: ignore [missing-import]
from langchain_community.document_loaders import Docx2txtLoader
# pyrefly: ignore [missing-import]
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Load the document
loader = Docx2txtLoader("data/ZeroDay_Context.docx")
documents = loader.load()

print("=" * 60)
print(f"Documents Loaded: {len(documents)}")
print("=" * 60)

# Create the text splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
)

# Split the document into chunks
chunks = text_splitter.split_documents(documents)

print(f"\nTotal Chunks Created: {len(chunks)}")

# Print the first three chunks
for i, chunk in enumerate(chunks[:3]):
    print("\n" + "=" * 60)
    print(f"Chunk {i + 1}")
    print("=" * 60)

    print(f"Characters: {len(chunk.page_content)}")
    print(f"Metadata: {chunk.metadata}")

    print("\nPreview:\n")
    print(chunk.page_content[:300])

try:
    print("Before first print")
    print(chunks[0].page_content[-250:])

    print("Before second print")
    print(chunks[1].page_content[:250])

    print("Done")
except Exception as e:
    print(e)