from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# What is claim extraction?
# Claim extraction is the process of breaking a generated answer into individual, independently verifiable factual statements.

# For example:
# A team can contain four students, and the team leader
# must submit the project within seven days.

# This contains three claims:
# Claim	Statement
    # 1	A team can contain four students.
    # 2	The team leader must submit the project.
    # 3	The project must be submitted within seven days.
# Each claim must be evaluated separately.

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite"
)

claim_prompt = ChatPromptTemplate.from_messages([
    ("system", """
    You are a factual claim extraction assistant.

    Rules:
    1. Extract individual factual claims from the answer.
    2. Each claim must be independently verifiable.
    3. Preserve the original meaning.
    4. Do not add new information.
    5. Do not verify the claims.
    6. Return one claim per line.
    7. Do not include numbering or bullet points.
    8. Ignore greetings and non-factual statements.
    9. Return an empty response if there are no factual claims.
    """),

    ("human", """
    Generated answer:
    {answer}
    """)
])

claim_chain = claim_prompt | model | StrOutputParser()


def extract_claims(answer):

    response = claim_chain.invoke({
        "answer": answer
    })
# For example:
# response = """Maximum four students.
# Two submissions within 24 hours.
# Registration fee is ₹500."""

# print(response.splitlines())


# Output:
# [
#     "Maximum four students.",
#     "Two submissions within 24 hours.",
#     "Registration fee is ₹500."
# ]    
    claims = [
        line.strip()
        for line in response.splitlines()    
        if line.strip()
    ]

    return claims

# for testing the function
answer = """
A project team may have at most four students.
Students can submit two projects within 24 hours.
The registration fee is ₹500.
"""

claims = extract_claims(answer)

for i, claim in enumerate(claims, start=1):
    print(f"Claim {i}: {claim}")

print("Total claims:", len(claims))