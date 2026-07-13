from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()

embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001"
)

text = "Docker is a containerization platform."

vector = embeddings.embed_query(text)

print(type(vector))
print(len(vector))
print(vector[:10])