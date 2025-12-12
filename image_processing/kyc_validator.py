# from langchain_openai import ChatOpenAI
from langchain_community.chat_models import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
import streamlit as st
import base64
import os


def encode_image(image_file):
    return base64.b64encode(image_file.read()).decode()

llm = ChatOllama(model = "llama3.2-vision", base_url = "http://127.0.0.1:11434")
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful assistant that can verify identification document."),
        (
            "human",
            [
                {"type": "text", "text": "Verify Identification details"},
                {"type": "text", "text": "Name: {user_name}"},
                {"type": "text", "text": "DOB: {user_dob}"},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,""{image}",
                        "detail": "low",
                    },
                },
            ],
        ),
    ]
)

chain = prompt | llm

st.title("KYC verification document")

st.write("Upload your identification document")
upload_image = st.file_uploader("Upload your document" , type=["jpeg", "png"])
user_name = st.text_input("Enter user name")
user_dob = st.date_input("Enter user date of birth")



if upload_image is not None and user_name and user_dob:
    image = encode_image(upload_image)
    response = chain.invoke({"user_name": user_name, "user_dob": user_dob, "image": image})
    st.write(response.content)