import streamlit as st
from click import prompt
from langchain.chains.qa_with_sources.stuff_prompt import template
from langchain.chains.summarize.map_reduce_prompt import prompt_template
from langchain_community.chat_models import ChatOllama
from langchain.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser


llm = ChatOllama(model = "mistral", base_url = "http://127.0.0.1:11434")

outline_prompt = PromptTemplate(
    input_variables=["topic"],
    template=""" You are an experienced blogger. 
    Create an outline for a blog post on the following topic: {topic}
    The outline should include following:
    - Introduction
    - 3 main points with subpoints
    - Conclusion
    """
)

introduction_prompt = PromptTemplate(
    input_variables=["outline"],
    template=""" Write an engaging introduction paragraph based on the following outline : {outline}.
    The introduction should hook reader and provide a brief overview of the topic
    """
)


first_chain = outline_prompt | llm | StrOutputParser ()
second_chain = introduction_prompt | llm

final_chain = first_chain | second_chain

st.title("Blog Post Generator")
topic = st.text_input("Enter the topic")


if topic:
    response = final_chain.invoke({"topic": topic})
    st.write(response.content)

