from Components.vector_store import store
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite"
)

prompt = ChatPromptTemplate.from_messages([
    ("system", """
    You are a university policy assistant.

    Rules:
    1. Answer only using the provided evidence.
    2. If evidence is complete, answer with citations.
    3. If evidence is partial, answer only the supported
       parts and identify missing information.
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


def generate_answer(question, k=3, threshold=0.5):

    results = store.similarity_search_with_score(
        question,
        k=k
    )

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

    answer = chain.invoke({
        "context": context,
        "question": question
    })

    return answer