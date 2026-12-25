from huggingface_hub import InferenceClient

client=InferenceClient()

completion=client.chat.completions.create(
    model="deepseek-ai/DeepSeek-V4.1-Flash",
    messages=[
        {
        "role":"user",
        "content":"hi i was learning langchain any instructions or advices"
        }
    ]
)

print(completion.choices[0].message)
