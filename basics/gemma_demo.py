import os

from langchain_community.chat_models import ChatOllama

OPENAPI_API_KEY = os.getenv("OPENAPI_API_KEY")

llm = ChatOllama(model="gemma:2b", base_url="http://127.0.0.1:11434")
question=input("Enter your question")
response = llm.invoke(question)

print(response.content)