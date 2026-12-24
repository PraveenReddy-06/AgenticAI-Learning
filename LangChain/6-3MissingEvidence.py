from vector_store import store
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite"
)

prompt = ChatPromptTemplate.from_messages([
    ("system", """
    You are a university policy assistant.

    Rules:
    1. Answer only using the provided evidence.
    2. If evidence is complete, answer with citations.
    3. If evidence is partial, answer only the supported parts
       and identify what information is missing.
    4. If evidence is insufficient, say:
       "The available documents do not contain enough information."
    5. Do not make assumptions or invent information.
    """),
    ("human", """
    Evidence:
    {context}

    Question:
    {question}
    """)
])

chain = prompt | model | StrOutputParser()


def generate_answer(question):

    results = store.similarity_search_with_score(
        question,
        k=3
    )

    threshold = 0.7
# An empty list evaluates to False in Python.
# If no Documents remain, we return immediately without executing chain.invoke().
# This saves LLM tokens, API usage and response time. The query embedding has already been generated, however.
    docs = [
        doc for doc, score in results
        if score >= threshold
    ]

    if not docs:
        return "No relevant evidence was found."

    context = "\n\n".join(
        f"[{i}] {doc.page_content}"
        for i, doc in enumerate(docs, start=1)
    )

    return chain.invoke({
        "context": context,
        "question": question
    })


question = "What is the team size and registration fee?"

print(generate_answer(question))