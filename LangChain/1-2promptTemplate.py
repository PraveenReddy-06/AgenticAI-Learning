from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_messages([
    ("system", "Explain a Python concept in exactly two sentences."),
    ("human", "Explain {topic}."),
])

formatted = prompt.invoke({
    "topic": "langchain"
})

print(formatted)