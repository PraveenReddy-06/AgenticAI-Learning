# 1. The problem
# Suppose our retriever achieves 100% Recall and 100% Precision.
# Question: How many students can join a project team?
# Retrieved evidence: A project team may have at most four students.
# Generated answer: A project team can have six students.

# Even with perfect retrieval, the LLM can generate an incorrect answer.
# Therefore, we must evaluate generation independently.

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite"
)

evaluation_prompt = ChatPromptTemplate.from_messages([
    ("system", """ You are an answer correctness evaluator.
    Compare the generated answer with the expected answer.
    Rules:
    1. Accept paraphrases with the same meaning.
    2. Check factual correctness and completeness.
    3. Do not require identical wording.
    4. Accept an appropriate acknowledgement of missing
       information when the expected answer requires it.
    Return CORRECT if all required information is correct.
    Return PARTIAL if some required information is missing
    but the provided information is correct.
    Return INCORRECT if there are material factual errors
    or the answer fails to answer the question.

    Return only one of these three words.
    """),

    ("human", """
    Question:
    {question}
    Expected answer:
    {expected_answer}
    Generated answer:
    {generated_answer}
    """)
])

evaluation_chain = (
    evaluation_prompt
    | model
    | StrOutputParser()
)

#  function definition
def evaluate_answer(question,expected_answer,generated_answer):
    verdict = evaluation_chain.invoke({
        "question": question,
        "expected_answer": expected_answer,
        "generated_answer": generated_answer
    })
    verdict = verdict.strip().upper()
    scores = {
        "CORRECT": 1.0,
        "PARTIAL": 0.5,
        "INCORRECT": 0.0
    }
    return verdict, scores.get(verdict)

# Test the evaluator

question = "What is the team size and submission limit?"
expected_answer = (
    "Maximum four students per team and "
    "two project submissions within 24 hours."
)
generated_answers = [
    "A team can have up to 4 students and "
    "students can submit two projects within 24 hours.",
    "A team can have a maximum of four students.",
    "A team can have six students and "
    "submit five projects per day."
]

for answer in generated_answers:
    verdict, score = evaluate_answer(
        question,
        expected_answer,
        answer
    )
    print("Answer:", answer)
    print("Verdict:", verdict)
    print("Score:", score)
    print("-" * 50)