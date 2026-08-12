import ollama

# Send a single prompt to your local model
response = ollama.generate(
    model='qwen2.5:14b', 
    prompt='Why is the sky blue? Answer in one short sentence.'
)

# Print the text response
print(response['response'])