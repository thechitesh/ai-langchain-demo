import streamlit as st
from langchain.prompts import ChatPromptTemplate
from langchain_community.chat_models import ChatOllama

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

prompt_template = ChatPromptTemplate.from_messages(
    [
        ("system", "You are an Agile coach. Answer any questions related to the agile process "),
        ("human", "{input}")
    ]
)


st.title("Agile Guide")

input = st.text_input("Enter the question")

chain = prompt_template | llm

if input:
    response = chain.invoke({"input": input})
    st.write(response.content)

