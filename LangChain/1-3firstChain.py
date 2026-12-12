from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

prompt=ChatPromptTemplate.from_messages([
    ("system", "Explain a Python concept in exactly two sentences."),
    ("human", "Explain {topic}."),
])

client=ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

chain = prompt | client
response = chain.invoke({"topic":"langchain"})
print(response.content)


