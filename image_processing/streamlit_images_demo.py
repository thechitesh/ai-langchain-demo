# from langchain_openai import ChatOpenAI
from langchain_community.chat_models import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
import streamlit as st
import base64
import os


def encode_image(image_file):
    return base64.b64encode(image_file.read()).decode()


OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
llm = ChatOllama(model = "llama3.2-vision", base_url = "http://127.0.0.1:11434")
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful assistant that can describe images."),
        (
            "human",
            [
                {"type": "text", "text": "{input}"},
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

upload_image = st.file_uploader("Upload your image" , type=["jpeg", "png"])
question = st.text_input("Enter a question about the image")


if question:
    image = encode_image(upload_image)
    response = chain.invoke({"input": "Explain", "image": image})
    st.write(response.content)