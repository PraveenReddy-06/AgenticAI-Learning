# ./.venv/Scripts/python.exe -m pip install ragas google-genai
import os
from dotenv import load_dotenv
from google import genai
from ragas.llms import llm_factory

# why initialize the model twice?

# Look at these two implementations:
# LangChain initialization
# model = ChatGoogleGenerativeAI(
#     model="gemini-3.5-flash-lite"
# )

# Creates a LangChain-compatible model interface.Ragas initialization
# evaluator_llm = llm_factory(
#     "gemini-3.5-flash-lite",
#     provider="google",
#     client=client
# )
# Creates a Ragas-compatible model interface.

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GOOGLE_API_KEY")
)

evaluator_llm = llm_factory(
    "gemini-3.5-flash-lite",
    provider="google",
    client=client
)

# testing the evaluator_llm initialization

print(type(evaluator_llm))
print("Ragas evaluator initialized successfully")