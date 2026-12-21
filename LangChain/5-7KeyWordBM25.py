# .\.venv\Scripts\python.exe -m pip install langchain-community rank-bm25
# Why do we need two packages?

# Package	            Responsibility
# langchain-community -	Provides BM25Retriever, the LangChain integration
# rank-bm25	-           Implements the actual BM25 ranking algorithm

from langchain_community.retrievers import BM25Retriever
from vector_store import docs

# BM25Retriever.from_documents(docs)
# This processes the text of each Document and builds a BM25 index.
retriever = BM25Retriever.from_documents(docs)

# Unlike InMemoryVectorStore, it does not convert the text into embedding vectors.
# retriever.k = 2
# Configures the retriever to return the top two ranked Documents.
retriever.k=2

question = "Can I upload a third project today?"

# Executes BM25 retrieval and returns list[Document].
# Notice that the execution method is the same as the vector retriever we learned earlier.
results = retriever.invoke(question)

for doc in results:
    print(doc.id)
    print(doc.page_content)
    print()
