from dotenv import load_dotenv

from ragas.testset import TestsetGenerator
from ragas.run_config import RunConfig

from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings
)

from Components.vector_store import docs

load_dotenv()

model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite"
)

embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001"
)

generator = TestsetGenerator.from_langchain(
    llm=model,
    embedding_model=embeddings
)

testset = generator.generate_with_langchain_docs(
    docs,
	# Requests five test samples    
    testset_size=5,
    run_config=RunConfig(max_workers=1)
)

df = testset.to_pandas()

print(df.to_string(index=False))