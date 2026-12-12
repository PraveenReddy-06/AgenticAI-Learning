from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

client = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

response=client.invoke("hi i was learning langchain any instructions or advices")

print(response.content)

print("This is clean response^^^^^^^^^^^^^^^^^^^^^^^^^^^^")
print(response.content[0]["text"])