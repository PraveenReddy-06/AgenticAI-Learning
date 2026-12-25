from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# For an answer containing 20 claims, our current implementation requires 21 logical LLM calls, excluding retries.
# This is not efficient for large-scale production evaluation.
#  We can later optimize it by verifying multiple claims in a single request using structured output.
load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite"
)

verification_prompt = ChatPromptTemplate.from_messages([
    ("system", """
    You are a factual claim verification assistant.

    Rules:
    1. Verify the claim using only the provided evidence.
    2. Do not use your own knowledge.
    3. Accept equivalent meanings and paraphrases.
    4. Return SUPPORTED if the evidence establishes
       the entire claim.
    5. Return UNSUPPORTED if the evidence contradicts
       the claim or does not establish it.
    6. Return only SUPPORTED or UNSUPPORTED.
    """),

    ("human", """
    Evidence:
    {context}

    Claim:
    {claim}
    """)
])

verification_chain = (
    verification_prompt
    | model
    | StrOutputParser()
)


def verify_claim(claim, context):

    verdict = verification_chain.invoke({
        "claim": claim,
        "context": context
    })

    return verdict.strip().upper()