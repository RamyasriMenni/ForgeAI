
from config.settings import MODEL_NAME, PROJECT_NAME
from modules.llm import create_ollama_client

# Create connection to Ollama
client = create_ollama_client()

print(f"Starting {PROJECT_NAME}...")
print(f"Using AI Model: {MODEL_NAME}")

# Ask the AI a question
try:
    response = client.chat(
        model=MODEL_NAME,
        messages=[
            {
                "role": "user",
                "content": "Explain what an AI Agent Factory does in simple English."
            }
        ]
    )
finally:
    client.close()

# Display AI response
print("\n===== FORGEAI AI RESPONSE =====")
print(response["message"]["content"])

