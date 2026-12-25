from sampleData.EvaluationDataset7 import evaluation_dataset
from Components.rag_pipeline import generate_answer
from Components.answer_evaluator import evaluate_answer
                # Question + expected answer
                    |
                # generate_answer(question)
                # Retrieval + answer generation
                    |                
                # evaluate_answer(question, expected_answer, generated_answer)
                #                       LLM-as-a-Judge
                # CORRECT                 # PARTIAL                # INCORRECT
                # 1.0                      # 0.5                # 0.0
                    |
                # Calculate average correctness

scores = []

for sample in evaluation_dataset:

    question = sample["question"]
    expected_answer = sample["expected_answer"]

    generated_answer = generate_answer(
        question,
        k=3,
        threshold=0.5
    )

    verdict, score = evaluate_answer(
        question,
        expected_answer,
        generated_answer
    )

    print("Question:", question)
    print("Expected:", expected_answer)
    print("Generated:", generated_answer)
    print("Verdict:", verdict)
    print("Score:", score)
    print("-" * 50)

    if score is not None:
        scores.append(score)

if scores:
    average = sum(scores) / len(scores)

    print(f"Average correctness: {average:.2%}")

print("Evaluated questions:", len(scores))
print("Total questions:", len(evaluation_dataset))