from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser


load_dotenv()

prompt=ChatPromptTemplate.from_messages([
    ("system", "Explain a technical concept in exactly two sentences."),
    ("human", "Explain {topic}."),
])

client=ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

parser=StrOutputParser()

chain = prompt | client | parser

#but it wont work if there is other {parser like topic} here there is only 1 variable so it worked.
topics=["langchain", "Python", "machine learning", "blockchain", "quantum computing"]

# Imagine an app receives three topics. You could call chain.invoke(...) three times, but LangChain also provides batch(...)
responses = chain.batch(topics)
for response in responses:
    print(response)