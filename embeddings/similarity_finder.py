import os
import numpy as np
# from langchain_community.chat_models import ChatOllama
from langchain_community.embeddings import OllamaEmbeddings


OPENAPI_API_KEY = os.getenv("OPENAPI_API_KEY")

llm = OllamaEmbeddings(model="gemma:2b", base_url="http://127.0.0.1:11434")
text1 = input("Enter your text1")
text2 = input("Enter your text2")
response1 = llm.embed_query(text1)
response2 = llm.embed_query(text2)

similarity_score = np.dot(response1, response2)
print(similarity_score)