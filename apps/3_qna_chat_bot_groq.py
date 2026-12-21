from dotenv import load_dotenv
load_dotenv()
import os

from langchain_groq import ChatGroq
from langchain_community.utilities import GoogleSerperAPIWrapper
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

import streamlit as st
serper_api_key = os.getenv("SERPER_API_KEY")

model = ChatGroq(model='openai/gpt-oss-20b')
search = GoogleSerperAPIWrapper(serper_api_key=serper_api_key)
memory = InMemorySaver()

if "memory" not in st.session_state:
    st.session_state.memory = memory
    st.session_state.history = []



agent = create_agent(
    model=model,
    tools=[search.run],
    checkpointer=memory,
    system_prompt="You are a amazing ai agent and can search on google as well",
    
)

print(st.session_state.memory)


# Building web interface

st.subheader("QuickAnswer - Answers at the speed of thought")


for messages in st.session_state.history:
    role = messages['role']
    content = messages['content']
    st.chat_message(role).markdown(content)


query = st.chat_input("Ask Anything ?")
if query:
    st.chat_message('User').markdown(query)
    st.session_state.history.append({"role":"user","content":query})

    response = agent.stream(
        {"messages":[{"role":"user","content":query}]},
        {"configurable":{"thread_id":"1"}},
        stream_mode="messages"
    )

    ai_container = st.chat_message("ai")
    with ai_container:
        space = st.empty()

        message = ""

        for chunk in response:
            message = message + chunk[0].content
            space.write(message)
        
        st.session_state.history.append({"role":"ai", "content":message})
