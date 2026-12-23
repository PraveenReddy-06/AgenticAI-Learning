from vector_store import store
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

retriever = store.as_retriever(
    search_kwargs={"k": 2}
)

model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite"
)

prompt = ChatPromptTemplate.from_messages([
    ("system", """
    You are a university policy assistant.
    Answer the question using only the provided context.
    If the context contains insufficient information,
    say that the information is unavailable.
    """),
    ("human", """
    Context:
    {context}

    Question:
    {question}
    """)
])

chain = prompt | model | StrOutputParser()

question = "Can I upload a third project today?"

docs = retriever.invoke(question)

context = "\n\n".join(
    doc.page_content for doc in docs
)

answer = chain.invoke({
    "context": context,
    "question": question
})

print(answer)