import os

# from langchain_community.chat_models import ChatOllama
from langchain_community.embeddings import OllamaEmbeddings


OPENAPI_API_KEY = os.getenv("OPENAPI_API_KEY")

llm = OllamaEmbeddings(model="mistral", base_url="http://127.0.0.1:11434")
text = input("Enter your text")
response = llm.embed_query(text)

print(response)