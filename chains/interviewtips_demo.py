import streamlit as st
from click import prompt
from langchain.chains.qa_with_sources.stuff_prompt import template
from langchain.chains.summarize.map_reduce_prompt import prompt_template
from langchain_community.chat_models import ChatOllama
from langchain.prompts import PromptTemplate


llm = ChatOllama(model = "mistral", base_url = "http://127.0.0.1:11434")

prompt_template = PromptTemplate(
    input_variables=["company", "position", "strengths", "weakness"],
    template = """
    You are a career coach. Provide a tailored interview tips for the
    position of {position} at company {company}.
    Highlights your strengths in {strength} and prepare for questions 
    about your weakness such as {weakness}. 
    
    """
)


st.title("Interview Tips Generator")

company = st.text_input("Company Name")
position = st.text_input("Position Title")
strength = st.text_area("Your strengths", height=100)
weakness = st.text_area("Your weakness", height=100)

if company and position and strength and weakness:
    response = llm.invoke(prompt_template.format(company = company, position = position, strength = strength, weakness=weakness))
    st.write(response.content)

