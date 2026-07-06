import streamlit as st
from langchain_openai import ChatOpenAI
from langchain_community.utilities.sql_database import SQLDatabase
from langchain_community.agent_toolkits.sql.toolkit import SQLDatabaseToolkit
from langchain.agents import create_react_agent, AgentExecutor
from langchain.prompts import PromptTemplate
from langchain import hub

from decouple import config


model = ChatOpenAI(
    api_key=config('OPENAI_API_KEY'),
    model='gpt-4'
    )


st.set_page_config(page_title='Chat PyGPT', page_icon='')
st.header('Chat com seus documentos (RAG)')

with st.sidebar:
    st.header("Upload de arquivos")
    uploaded_files = st.file_uploader(
        label='Faça o upload de pdf',
        type=['pdf'],
        accept_multiple_files=True
    )

    model_options = [
        'gpt-3.5-turbo',
        'gpt-4',
        'gpt-4-turbo'
    ]

    selected_model = st.sidebar.selectbox(label='Selecione o modelo LLM', options=model_options)

question = st.chat_input('Como posso ajudar?')