from vector_store import store
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite"
)

# 1. Generation prompt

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


# 2. Verification prompt

verification_prompt = ChatPromptTemplate.from_messages([
    ("system", """
    You are an evidence verification assistant.

    Check whether every factual claim in the answer
    is supported by the provided evidence.

    Do not use your own knowledge.

    Return SUPPORTED if all factual claims are supported.
    Otherwise, return UNSUPPORTED.

    Return only one of these two words.
    """),
    ("human", """
    Question:
    {question}

    Evidence:
    {context}

    Generated answer:
    {answer}
    """)
])

verification_chain = (
    verification_prompt
    | model
    | StrOutputParser()
)


# 3. Define the complete workflow

def generate_answer(question):

    results = store.similarity_search_with_score(
        question,
        k=3
    )

    threshold = 0.5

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

    verdict = verification_chain.invoke({
        "context": context,
        "question": question,
        "answer": answer
    })

    print("Generated answer:", answer)
    print("Verification verdict:", verdict)

    if verdict.strip().upper() == "SUPPORTED":
        return answer

    return "The generated answer could not be verified."


# 4. Execute the workflow

question = "What is the team size and registration fee?"

print("\nFinal answer:", generate_answer(question))