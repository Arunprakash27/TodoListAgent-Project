from dotenv import load_dotenv
import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import ChatPromptTemplate
from langchain.schema.output_parser import StrOutputParser
from langchain.tools import tool
from langchain.agents import create_openai_tools_agent,AgentExecutor
from langchain_core.prompts import MessagesPlaceholder
from todoist_api_python.api import TodoistAPI
from langchain_core.messages import HumanMessage, AIMessage

load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")

todoist=TodoistAPI(os.getenv("TODO_LIST_APIKEY"))

@tool
def create_add_tasks(task,desc=None):
    """ Simple Doc String implementation required 
    if not provided error: ValueError: Function must have a docstring if description not provided.
    """
    print(f"task from user is {task}")
    todoist.add_task(content=task,description=desc)
    print("task added")



prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
    You are a helpful AI assistant designed to help users manage their to-do list.
    - If the user expresses an intention to remember, schedule, save, track, or note something, treat it as a task and call the appropriate tool to add it.
    - If the user is simply chatting or asking a question, respond naturally and helpfully without using tools.
    - Keep responses clear, friendly, and concise.
"""
    ),
    MessagesPlaceholder("history"),
    ("human", "{user_input}"),
    MessagesPlaceholder("agent_scratchpad")
])


tools=[create_add_tasks]


# Initialize LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    api_key=api_key,
    temperature=0.3
)

agent= create_openai_tools_agent(llm,tools,prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools,verbose=False)
history=[]

# Chat loop
while True:
    user_input = input("You: ")

    if user_input.lower() in ["exit", "quit", "bye"]:
        print("AI: Goodbye")
        break

    response = agent_executor.invoke({"user_input": user_input, "history": history})
    print("AI:", response['output'], "\n")
    history.append(HumanMessage(content=user_input))
    history.append(AIMessage(content=response['output']))
