from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore

load_dotenv()

docs = [
    Document(
        page_content="Merge sort divides a list, sorts each half, then merges them.",
        metadata={"source": "sorting_notes", "topic": "merge sort"},
    ),
    Document(
        page_content="Quick sort partitions a list around a pivot.",
        metadata={"source": "sorting_notes", "topic": "quick sort"},
    ),
    Document(
        page_content="A Python decorator wraps a function to extend its behavior.",
        metadata={"source": "python_notes", "topic": "decorators"},
    ),
]

embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
store = InMemoryVectorStore(embeddings)

for doc in docs:
    store.add_documents(documents=[doc])

query="Which algorithm uses a pivot?"


retrived = store.similarity_search(query,k=1)
print(retrived)