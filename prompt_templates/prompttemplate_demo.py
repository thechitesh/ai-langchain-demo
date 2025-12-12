import streamlit as st
from click import prompt
from langchain.chains.qa_with_sources.stuff_prompt import template
from langchain.chains.summarize.map_reduce_prompt import prompt_template
from langchain_community.chat_models import ChatOllama
from langchain.prompts import PromptTemplate


llm = ChatOllama(model = "mistral", base_url = "http://127.0.0.1:11434")

prompt_template = PromptTemplate(
    input_variables=["country", "no_of_paras", "language"],
    template="""
     You are an expert in traditional cuisines. You can provide information
     about a specific dish from specific country.
     Avoid giving information about fictional places. If the country is fictional or non-existent answer: I don't know.
     Answer the question : What is the traditional cuisine of the {country} ?
     Answer in {no_of_paras} short paras in {language}.
    """
)

st.title("Cuisine Info")

country = st.text_input("Enter your Country:")
no_of_paras = st.number_input("Enter your number of Paras:", min_value=1, max_value=5)
language = st.text_input("Enter your Language")

if country:
    response = llm.invoke(prompt_template.format(country = country, no_of_paras = no_of_paras, language = language))
    st.write(response.content)

