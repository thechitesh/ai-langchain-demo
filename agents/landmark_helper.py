# from langchain_openai import ChatOpenAI
from langchain_community.chat_models import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain import hub
from langchain.agents import create_react_agent, AgentExecutor
from langchain_community.agent_toolkits.load_tools import load_tools
import streamlit as st
import base64
import os



def encode_image(image_file):
    return base64.b64encode(image_file.read()).decode()


OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
llm = ChatOllama(model = "llama3.2-vision", base_url = "http://127.0.0.1:11434")
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful assistant that can identify a landmark."),
        (
            "human",
            [
                {"type": "text", "text": "return the landmark name"},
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

st.title("Landmark Helper")

upload_image = st.file_uploader("Upload your image" , type=["jpeg", "png"])
question = st.text_input("Enter a question about the landmark")

task = None
if question:
    image = encode_image(upload_image)
    response = chain.invoke({"input": "Explain", "image": image})
    task = question + response.content


prompt = hub.pull("hwchase17/react")

tools = load_tools(["wikipedia", "ddg-search"])
agent = create_react_agent(llm, tools, prompt)

agent_executor = AgentExecutor(agent = agent, tools= tools, verbose=True)


if task:
    response = agent_executor.invoke({"input": task + " without explanation"})
    st.write(response["output"])