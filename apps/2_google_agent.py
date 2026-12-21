from dotenv import load_dotenv
load_dotenv()
import os

from langchain_community.utilities import GoogleSerperAPIWrapper
from langchain.agents import create_agent
from langchain_groq import ChatGroq

from langgraph.checkpoint.memory import InMemorySaver
serper_api_key = os.getenv('SERPER_API_KEY')

model = ChatGroq(model='openai/gpt-oss-20b')
search = GoogleSerperAPIWrapper(serper_api_key=serper_api_key)
memory = InMemorySaver()

agent = create_agent(
    model=model,
    tools=[search.run],
    checkpointer=memory,
    system_prompt='You are an agent and can search on google for user query'
)


while True:
    query = input("User :")
    if query.lower() == 'quit':
        print("Bye")
        break
    response = agent.invoke(
        {"messages":[{"role":"user","content":query}]},
        {"configurable":{"thread_id":"1"}}

    )
    print(f"AI: {response['messages'][-1].content}")
