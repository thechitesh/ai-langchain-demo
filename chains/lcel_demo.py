import streamlit as st
from click import prompt
from langchain.chains.qa_with_sources.stuff_prompt import template
from langchain.chains.summarize.map_reduce_prompt import prompt_template
from langchain_community.chat_models import ChatOllama
from langchain.prompts import PromptTemplate
from langchain_core.runnables import chain

llm = ChatOllama(model = "mistral", base_url = "http://127.0.0.1:11434")

# prompt_template = PromptTemplate(
#     input_variables=["country", "no_of_paras", "language"],
#     template="""
#      You are an expert in traditional cuisines. You can provide information
#      about a specific dish from specific country.
#      Avoid giving information about fictional places. If the country is fictional or non-existent answer: I don't know.
#      Answer the question : What is the traditional cuisine of the {country} ?
#      Answer in {no_of_paras} short paras in {language}.
#     """
# )

prompt_template = PromptTemplate(
    input_variables=["city", "month", "language", "budget"],
    template = """
    Welcome to the {city} travel guide !
    If you are visiting in the {month}, here's what you can do.
        1. Must-visit attractions
        2. Local cuisine you must try.
        3. Useful phrases in {language}.
        4. Tips for travelling in {budget} budget.
    Enjoy your trip !
    
    """
)


st.title("Travel Guide")

city = st.text_input("Enter your City:")
month = st.text_input("Enter your month of Travel:")
language = st.text_input("Enter your Language")
budget = st.selectbox("Travel Budget", ["Low", "Medium", "High"])

chain = prompt_template | llm

if city and language and month and budget:
    response = chain.invoke({"city": city, "month": month, "language": language, "budget": budget})
    st.write(response.content)

