import os

from langchain_community.chat_models import ChatOllama
from langchain.prompts import ChatPromptTemplate
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain



llm = ChatOllama(model = "mistral", base_url = "http://127.0.0.1:11434")

embeddings = OllamaEmbeddings(model="mistral", base_url="http://127.0.0.1:11434")



document = TextLoader("product-data.txt").load()
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunk = text_splitter.split_documents(document)

vector_store = Chroma.from_documents(chunk, embeddings)

retriever = vector_store.as_retriever()



prompt_template = ChatPromptTemplate.from_messages(
    [
        ("system", """ You are an assistant for answering questions. Use
            the provided context to respond. If the answer isn't clear, acknowledge that 
            you don't know. Limit your response to three concise sentences.
            {context} 
        """),
        ("human", "{input}")
    ]
)

qa_chain = create_stuff_documents_chain(llm, prompt_template)
rag_chain = create_retrieval_chain(retriever, qa_chain)

print("Chat with document ")
question = input(" Your question")

if question:
    response = rag_chain.invoke({"input": question})
    print(response['answer'])