import os

# from langchain_community.chat_models import ChatOllama
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
# from langchain_community.vectorstores import FAISS


OPENAPI_API_KEY = os.getenv("OPENAPI_API_KEY")

llm = OllamaEmbeddings(model="mistral", base_url="http://127.0.0.1:11434")

# llm = OllamaEmbeddings(model="gemma:2b", base_url="http://127.0.0.1:11434")


document = TextLoader("job_listings.txt").load()
text_splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=10)
chunk = text_splitter.split_documents(document)

db = Chroma.from_documents(chunk, llm)
# db = FAISS.from_documents(chunk, llm)
retriever = db.as_retriever()

text = input("Enter your query")
# embedding_vector = llm.embed_query(text)
# docs = db.similarity_search_by_vector(embedding_vector)
docs = retriever.invoke(text)
print(docs)

# for doc in docs:
#     print(doc.page_content)

# print(docs[0].page_content)