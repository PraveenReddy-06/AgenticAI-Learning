from ragas.metrics.collections import (
    Faithfulness,
    ContextPrecision,
    ContextRecall
)

from Components.Ragas8  import evaluator_llm

faithfulness = Faithfulness(llm=evaluator_llm)
precision = ContextPrecision(llm=evaluator_llm)
recall = ContextRecall(llm=evaluator_llm)

question = "What is the maximum team size?"

answer = "A team can have six students."

reference = "A team can have at most four students."

contexts = [
    "A project team may have at most four students.",
    "Draft projects are visible only to their authors."
]

f = faithfulness.score(
    user_input=question,
    response=answer,
    retrieved_contexts=contexts
)

p = precision.score(
    user_input=question,
    reference=reference,
    retrieved_contexts=contexts
)

r = recall.score(
    user_input=question,
    reference=reference,
    retrieved_contexts=contexts
)

print("Faithfulness:", f.value)
print("Context Precision:", p.value)
print("Context Recall:", r.value)