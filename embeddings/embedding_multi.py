import os
from langchain_community.embeddings import OllamaEmbeddings


OPENAPI_API_KEY = os.getenv("OPENAPI_API_KEY")

llm = OllamaEmbeddings(model="gemma:2b", base_url="http://127.0.0.1:11434")

response = llm.embed_documents(
    [
        "I love playing video game",
        "I am going to the movie",
        "I love coding",
        "Hello World !"
    ]
)

print(len(response))
print(response[0])