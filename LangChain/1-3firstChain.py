from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()

prompt=ChatPromptTemplate.from_messages([
    ("system", "Explain a Python concept in exactly two sentences."),
    ("human", "Explain {topic}."),
])

client=ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
 
# The reason to connect them is that the whole workflow now has one input and one call. 
# The dictionary goes to prompt; the formatted messages go to client; the model’s message comes back. 
# You can reuse that workflow with another topic without manually passing the intermediate result each time.
# . The value is in managing the workflow,
chain = prompt | client

response = chain.invoke({"topic":"langchain"})
print()
print(response.content)


print("this is exact response:",response.content[0]["text"])

