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

chunks = chain.stream("LangChain")
# Python can iterate before the full response exists. 
# A stream is an iterator that produces values over time. 
# It does not need to hold every value when the for loop starts.
for chunk in chunks:
    print(chunk, end="", flush=True)

print()