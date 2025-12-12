
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_community.chat_models import ChatOllama
from langchain_community.chat_message_histories.in_memory import ChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory


llm = ChatOllama(model = "mistral", base_url = "http://127.0.0.1:11434")

prompt_template = ChatPromptTemplate.from_messages(
    [
        ("system", "You are an Agile coach. Answer any questions related to the agile process "),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}")
    ]
)


chain = prompt_template | llm
history_for_chain = ChatMessageHistory()
chain_with_history = RunnableWithMessageHistory (
    chain,
    lambda session_id:history_for_chain,
    input_messages_key = "input",
    history_messages_key="chat_history"
)


print("Agile Guide")

question = input("Enter the question")


while True:
    if question:
        response = chain_with_history.invoke({"input": question}, {"configurable": {"session_id": "abc123"}} )
        print(response.content)

print("HISTORY")
print(history_for_chain)
