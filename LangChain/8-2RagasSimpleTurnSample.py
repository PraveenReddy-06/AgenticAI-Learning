from ragas import SingleTurnSample, EvaluationDataset

sample1 = SingleTurnSample(
    user_input="What is the maximum team size?",
    response="A maximum of four students.",
    retrieved_contexts=[
        "A project team may have at most four students."
    ],
    reference="Maximum four students."
)

sample2 = SingleTurnSample(
    user_input="How many projects can I submit in 24 hours?",
    response="You can submit five projects.",
    retrieved_contexts=[
        "Students may submit up to two projects in a 24-hour period."
    ],
    reference="Maximum two projects."
)

dataset = EvaluationDataset(
    samples=[sample1, sample2]
)

for sample in dataset.samples:

    print("Question:", sample.user_input)
    print("Response:", sample.response)
    print("Context:", sample.retrieved_contexts)
    print("Reference:", sample.reference)
    print("-" * 50)