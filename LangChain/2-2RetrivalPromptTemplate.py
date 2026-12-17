from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser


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

store.add_documents(documents=docs)

question = "Which algorithm uses a pivot?"

hits = store.similarity_search(question, k=1)
context = hits[0].page_content

prompt = ChatPromptTemplate.from_messages([
    ("system", "Answer using only the provided context. "
               "If the answer is absent, say you do not know."),
    ("human", "Context:\n{context}\n\nQuestion:\n{question}"),
])

client = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
chain = prompt | client | StrOutputParser()

answer = chain.invoke({"context": context, "question": question})
print(answer)
# print("Retrieved:", hits[0].page_content)
# hits[0] is not the page content. It is the first Document in the list returned by similarity_search().
# hits                 → list of Documents
# hits[0]              → first Document
# hits[0].page_content → text inside that Document
# hits[0].metadata     → its source information
