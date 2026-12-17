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

async def main():
    async for chunk in chain.astream("Langchain"):
        print(chunk, end="", flush=True)
    print()

asyncio.run(main())


# Here’s what happens when you run it:
# 1. asyncio.run(main()) starts the async function.
# 2. chain.astream(...) starts the model request.
# 3. While waiting for the next chunk, main() can pause.
# 4. When a chunk arrives, the loop resumes and prints it.
# With only one task, that ability to pause won’t look much different from your earlier stream() example. 
# It becomes useful when we run two requests together: while request A waits, Python can advance request B.


# Why each part is there
# - async def main() defines a function that can pause while waiting for I/O.
# - chain.astream(...) starts an asynchronous stream.
# - async for receives chunks as they arrive. A normal for cannot iterate over this async stream.
# - asyncio.run(main()) starts the async function from your ordinary Python script.
# Without async, your earlier chain.stream(...) is still perfectly valid for one terminal session. We’re introducing async because your next goal is multiple streams at the same time, like separate users connected to one backend.
