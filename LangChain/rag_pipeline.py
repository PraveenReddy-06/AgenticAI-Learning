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