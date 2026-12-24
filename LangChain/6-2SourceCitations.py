from vector_store import store
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

retriever = store.as_retriever(
    search_kwargs={"k": 3}
)

model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite"
)

prompt = ChatPromptTemplate.from_messages([
    ("system", """
    You are a university policy assistant.

    Rules:
    1. Answer using only the provided context.
    2. Cite the supporting source for each factual claim.
    3. Use citation numbers such as [1] or [2].
    4. Never invent source identifiers.
    5. If evidence is insufficient, say so.
    """),
    ("human", """
    Context:
    {context}

    Question:
    {question}
    """)
])

chain = prompt | model | StrOutputParser()

question = "How many projects can I submit and how many students can join a team?"

docs = retriever.invoke(question)

context = "\n\n".join(
    f"[{i}] Source: {doc.metadata['source']}\n"
    f"Document ID: {doc.id}\n"
    f"Content: {doc.page_content}"
    for i, doc in enumerate(docs, start=1)
)

answer = chain.invoke({
    "context": context,
    "question": question
})

print("Answer:")
print(answer)

print("\nRetrieved Sources:")

for i, doc in enumerate(docs, start=1):
    print(f"[{i}] {doc.id}")
    print(doc.metadata["source"])
    print(doc.page_content)
    print()