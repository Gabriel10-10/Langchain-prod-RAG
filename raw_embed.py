from dotenv import load_dotenv
from openai import OpenAI
import os
import requests

load_dotenv()

client = OpenAI(api_key = os.getenv("OPEN_API_KEY"), base_url = os.getenv("OPENAI_API_BASE"))

conversation = client.chat.completions.create(
    model = os.getenv("OPENAI_MODEL_NAME"),
    messages = [
        {
            "role": "system",
            "content": "You are a helpful assistant."
        },
        {
            "role": "user",
            "content": "What is the capital of France?"
        }
    ]
)

print(conversation.choices[0].message.content)



# embedding using local ollama model
embedding = requests.post(
    "http://localhost:11434/api/embed",
    json={
        "model": "embeddinggemma",
        "input": "Your text string goes here"
    },
    timeout=60,
)
embedding.raise_for_status()

embedding = embedding.json()["embeddings"][0]
print(f"Dimensions: {len(embedding)}")

print(embedding)
print(len(embedding))