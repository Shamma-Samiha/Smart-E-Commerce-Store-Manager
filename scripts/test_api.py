import os
from dotenv import load_dotenv
from groq import Groq

# Load environment variables
load_dotenv()

# Get API key
api_key = os.getenv("GROQ_API_KEY")

# Initialize Groq client
client = Groq(api_key=api_key)




# Taking input 

question = input("Ask a question: ")


# Send a message to the AI model
response = client.chat.completions.create(
    model="openai/gpt-oss-20b",
    messages=[
        #{"role": "user", "content": "What is eCommerce?"}

        {"role": "system", "content": "Answer in a maximum of two lines."},
        {"role": "user", "content": question}
    ]
)

# Display the response
print(response.choices[0].message.content)


# Token usage display

print("Prompt tokens:", response.usage.prompt_tokens)
print("Completion tokens:", response.usage.completion_tokens)
print("Total tokens:", response.usage.total_tokens)




# One-line API connection test
# print(client.chat.completions.create(model="openai/gpt-oss-20b", messages=[{"role": "user", "content": "Hello"}]).choices[0].message.content)