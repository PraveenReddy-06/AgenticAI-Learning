from google import genai
from dotenv import load_dotenv

load_dotenv()

client = genai.Client()

response = client.interactions.create(
    model="gemini-3.5-flash-lite",
    input="hi i was learning langchain any instructions or advices",
)
print(response.output_text)