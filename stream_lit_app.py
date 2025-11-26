import streamlit as st
from dotenv import load_dotenv
import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import ChatPromptTemplate
from langchain.tools import tool
from langchain.agents import create_openai_tools_agent, AgentExecutor
from langchain_core.prompts import MessagesPlaceholder
from todoist_api_python.api import TodoistAPI
from langchain_core.messages import HumanMessage, AIMessage


load_dotenv()
google_api_key = os.getenv("GOOGLE_API_KEY")
todo_api_key = os.getenv("TODO_LIST_APIKEY")


todoist = TodoistAPI(todo_api_key)


@tool
def create_add_tasks(task, desc=None):
    """Add a task to Todoist inbox."""
    todoist.add_task(content=task, description=desc)
    return f"Task added: {task}"

tools = [create_add_tasks]


prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
    You are an AI assistant that helps users manage their to-do list.
    - If user asks to remember or add something, call the task tool.
    - If it's casual chat, respond normally.
    - Keep responses short, friendly, and helpful.
"""
    ),
    MessagesPlaceholder("history"),
    ("human", "{user_input}"),
    MessagesPlaceholder("agent_scratchpad")
])

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    api_key=google_api_key,
    temperature=0.3
)

# Create agent
agent = create_openai_tools_agent(llm, tools, prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=False)

# -------------------------------
# STREAMLIT UI
# -------------------------------
st.set_page_config(page_title="AI Todo Assistant", page_icon="📝")

st.title("AI To-Do Assistant")
st.write("Chat with the AI to add tasks to your Todoist Inbox.")

# Keep message history inside Streamlit session state
if "history" in st.session_state:
    history = st.session_state.history
else:
    history = []
    st.session_state.history = history

# Text input box for user message
user_input = st.text_input("Type something...")

# When user submits message
if st.button("Send") and user_input.strip():
    
    response = agent_executor.invoke({"user_input": user_input, "history": history})
    
    history.append(HumanMessage(content=user_input))
    history.append(AIMessage(content=response["output"]))

    # Store history back
    st.session_state.history = history

    # Display AI response
    st.success(response["output"])

# Display past messages
st.subheader("Chat History")
for msg in history:
    if isinstance(msg, HumanMessage):
        st.write(f"🧑 You: {msg.content}")
    else:
        st.write(f"🤖 AI: {msg.content}")