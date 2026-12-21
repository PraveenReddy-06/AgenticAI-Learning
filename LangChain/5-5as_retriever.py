from vector_store import store


question="Can I upload a third project today?"


retriver=store.as_retriever(
    search_type="similarity",
    search_kwargs={"k":1}
)

results= retriver.invoke(question)

for doc in results:
    print(doc.id)
    print(doc.page_content)
    print()
