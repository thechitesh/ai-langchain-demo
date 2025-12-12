import streamlit as st
from langchain_community.chat_models import ChatOllama
from langchain.globals import set_debug

set_debug(True)

llm = ChatOllama(model = "gemma:2b", base_url = "http://127.0.0.1:11434")

st.title("Ask Anything")

question = st.text_input("Enter your question")

if question:
    response = llm.invoke(question)
    st.write(response.content)

