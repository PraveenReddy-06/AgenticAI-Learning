from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
import asyncio


load_dotenv()

prompt=ChatPromptTemplate.from_messages([
    ("system", "Explain a technical concept in exactly two sentences."),
    ("human", "Explain {topic}."),
])

client=ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

parser=StrOutputParser()

chain = prompt | client | parser

async def stream_answer(request_id, topic):
    async for chunk in chain.astream(topic):
        print(f"{request_id}: {chunk!r}", flush=True)

async def main():
    await asyncio.gather(
        stream_answer("A", "LangChain"),
        stream_answer("B", "Python decorators"),
    )

asyncio.run(main())
