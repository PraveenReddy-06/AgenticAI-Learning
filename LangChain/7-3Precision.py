from vector_store import store
from evaluation_dataset import evaluation_dataset

# Notice the only major difference.
# # Recall
# len(common) / len(expected)

# # Precision@K
# len(common) / k

# In a production RAG system, we generally want high Recall and high Precision.
# High Recall ensures that the necessary evidence is available. 
# High Precision reduces unnecessary context, token consumption and potentially distracting information.
# This is also why we previously learned hybrid search and reranking. A good reranker can move relevant Documents higher in the ranking, allowing us to retrieve fewer Documents without sacrificing Recall.

def calculate_precision(expected_ids, retrieved_ids, k):
    expected = set(expected_ids)
    retrieved = set(retrieved_ids[:k])
    if k <= 0:
        return None
    common = expected & retrieved
    return len(common) / k

k = 3

retriever = store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": k}
)

precision_scores = []

for sample in evaluation_dataset:
    question = sample["question"]
    expected_ids = sample["expected_doc_ids"]
    docs = retriever.invoke(question)
    retrieved_ids = [
        doc.id for doc in docs
    ]
    precision = calculate_precision(
        expected_ids,
        retrieved_ids,
        k
    )
    print("Question:", question)
    print("Expected:", expected_ids)
    print("Retrieved:", retrieved_ids)
    print("Precision:", precision)
    print("-" * 50)
    if precision is not None:
        precision_scores.append(precision)


if precision_scores:
    average_precision = (
        sum(precision_scores) / len(precision_scores)
    )
    print(
        f"Average Precision@{k}: "
        f"{average_precision:.2%}"
    )