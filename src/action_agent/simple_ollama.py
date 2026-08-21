import ollama

response = ollama.generate(
    model="gemma4:e4b", 
    prompt="Why is the sky blue? Answer in one sentence."
)

print(response["response"])