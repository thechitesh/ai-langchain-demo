import streamlit as st
from langchain.prompts import PromptTemplate
from langchain_community.chat_models import ChatOllama
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser

llm = ChatOllama(model = "mistral", base_url = "http://127.0.0.1:11434")

product_prompt = PromptTemplate(
    input_variables=["product_name", "feature"],
    template=""" You are an experienced marketing specialist. 
    Create a catchy subject line for marketing email prompting the
    the following product: {product_name}.
    Highlight these features : {feature}.
    Respond only with subject line.
    """
)

email_prompt = PromptTemplate(
    input_variables=["subject_line", "product_name", "target_audience"],
    template=""" Write a marketing email of 300 words for the product {product_name}.
    Use subject line : {subject_line}. Tailor the message for the following target audience 
    : {target_audience}. Format the output as JSON object with three keys: 'subject', 'audience', 'email'  
    and fill them with values.
    
    """
)


first_chain = product_prompt | llm | StrOutputParser ()
second_chain = email_prompt | llm | JsonOutputParser()

final_chain = first_chain | (lambda subjectLine:{"subject_line": subjectLine, "product_name": productName, "target_audience": targetAudience}) | second_chain

st.title("Marketing Mail Generator")
productName = st.text_input("Enter the Product name")
productFeature = st.text_input("Enter the Product feature")
targetAudience = st.text_input("Enter the Target audience ")


if productName and productFeature and targetAudience:
    response = final_chain.invoke({"product_name": productName, "feature": productFeature})
    st.write(response)

