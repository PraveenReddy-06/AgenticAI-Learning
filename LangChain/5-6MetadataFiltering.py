from vector_store import store

question="Can I upload a third project today?"

retriever=store.as_retriever(
    search_type="similarity",
    search_kwargs={
        "k":1,
        "filter": lambda doc:doc.metadata["topic"]=="team" }
# search chese docs in tegggistundi metadata filtering aa taginchina dantlo nundi relavent docs ni search chesedi similarity search
# In InMemoryVectorStore, metadata filtering restricts the eligible documents before similarity ranking.
# Even though we specified k=3, only one Document is returned because only one satisfies the condition.       
)

results=retriever.invoke(question)

for doc in results:
    print(doc.page_content)
    print()