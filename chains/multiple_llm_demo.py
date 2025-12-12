import streamlit as st
from click import prompt
from langchain.chains.qa_with_sources.stuff_prompt import template
from langchain.chains.summarize.map_reduce_prompt import prompt_template
from langchain_community.chat_models import ChatOllama
from langchain.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser


llm1 = ChatOllama(model = "mistral", base_url = "http://127.0.0.1:11434")
llm2 = ChatOllama(model = "gemma:2b", base_url = "http://127.0.0.1:11434")

title_prompt = PromptTemplate(
    input_variables=["topic"],
    template=""" You are an experienced speech writer. 
    You need craft an impactful speech on the following topic : {topic}
    Answer exactly with one title.
    """
)

speech_prompt = PromptTemplate(
    input_variables=["title"],
    template=""" You need to write a powerful speech of 350 words
    for the following title: {title}.
    """
)


first_chain = title_prompt | llm1 | StrOutputParser () |(lambda title:(st.write(title), title)[1])
second_chain = speech_prompt | llm2

final_chain = first_chain | second_chain

st.title("Speech Generator")
topic = st.text_input("Enter the topic")


if topic:
    response = final_chain.invoke({"topic": topic})
    st.write(response.content)

