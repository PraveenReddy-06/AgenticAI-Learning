from vector_store import store
from sampleData.EvaluationDataset7 import evaluation_dataset

# \[
#   Recall = Relevant retrieved / Total relevant in corpus
#   Precision@K = Relevant retrieved in top K / K 
# \]

def calculate_recall(expected_ids, retrieved_ids):

    expected = set(expected_ids)
    retrieved = set(retrieved_ids)

    if not expected:
        return None

    common = expected & retrieved

    return len(common) / len(expected)


k = 3

retriever = store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": k}
)

recall_scores = []

for sample in evaluation_dataset:

    question = sample["question"]
    expected_ids = sample["expected_doc_ids"]

    docs = retriever.invoke(question)

    retrieved_ids = [
        doc.id for doc in docs
    ]

    recall = calculate_recall(
        expected_ids,
        retrieved_ids
    )

    print("Question:", question)
    print("Expected:", expected_ids)
    print("Retrieved:", retrieved_ids)
    print("Recall:", recall)
    print("-" * 50)

    if recall is not None:
        recall_scores.append(recall)


if recall_scores:

    average_recall = (
        sum(recall_scores) / len(recall_scores)
    )

    print(f"Average Recall@{k}: {average_recall:.2%}")