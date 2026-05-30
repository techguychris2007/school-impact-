from transformers import pipeline

chatbot = pipeline("text-generation", model="gpt2")

response = chatbot("Explain gravity", max_length=100)

print(response[0]["generated_text"])


from fastapi import FastAPI
from transformers import pipeline

app = FastAPI()

chatbot = pipeline("text-generation", model="gpt2")

@app.get("/chat")
def chat(prompt: str):

    response = chatbot(prompt, max_length=100)

    return {"response": response[0]["generated_text"]}