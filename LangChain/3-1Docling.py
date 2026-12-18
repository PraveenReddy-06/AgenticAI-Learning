from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser
from langchain_docling import DoclingLoader


load_dotenv()

loader=DoclingLoader(file_path="Bobburi_naveen.pdf")
docs=loader.load()

print("Number of chunks:", len(docs))

for index, doc in enumerate(docs[:3], start=1):
    print(f"\nChunk {index}")
    print("Text:", doc.page_content[:300])
    print("Metadata:", doc.metadata)


embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
store = InMemoryVectorStore(embeddings)


store.add_documents(documents=docs)

question = "what are technical skills of naveen?"

hits = store.similarity_search(question, k=2)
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