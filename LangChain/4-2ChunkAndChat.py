from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore

load_dotenv()

document = Document(
    page_content=(
        "A topic sentence introduces the main idea of a paragraph. "
        "Supporting sentences explain that idea with facts or examples.\n\n"
        "A concluding sentence closes the paragraph or leads to the next idea. "
        "A paragraph should keep its sentences focused on one main idea."
    ),
    metadata={"source": "paragraph_notes"},
)

splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=10,
)
chunks = splitter.split_documents([document])

print("Chunks to index:", len(chunks))
for chunk in chunks:
    print("CHUNK:", chunk.page_content)

embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
store = InMemoryVectorStore(embeddings)

store.add_documents(documents=chunks)

question = "What does a topic sentence do?"
hits = store.similarity_search(question, k=2)

print("\nQuestion:", question)
for hit in hits:
    print("Retrieved:", hit.page_content)
    print("Source:", hit.metadata["source"])

print(store.get_by_ids(["notes:3"]))