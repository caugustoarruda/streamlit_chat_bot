import streamlit as st
from langchain_openai import ChatOpenAI
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.utilities.sql_database import SQLDatabase
from langchain_community.agent_toolkits.sql.toolkit import SQLDatabaseToolkit
from langchain.agents import create_react_agent, AgentExecutor
from langchain.prompts import PromptTemplate
from langchain import hub
import tempfile
import os

from decouple import config

# db to persist rag
persist_directory = 'db'

def process_pdf(file):
    # here we receive a byte content and we need to save it in order to load it and split
    with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as temp_file:
        temp_file.write(file.read())
        temp_file_path = temp_file.name
    
    loader = PyPDFLoader(temp_file_path)
    docs = loader.load()

    os.remove(temp_file_path)
    text_spliter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=400)
    chunks = text_spliter.split_documents(documents=docs)
    return chunks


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

    if uploaded_files:
        with st.spinner('Processando documentos...'):
            all_chuncks = []
            for uploaded_file in uploaded_files:
                # chunck file
                chunks = process_pdf(file=uploaded_file)
                all_chuncks.extend(chunks)
            print(all_chuncks)

    model_options = [
        'gpt-3.5-turbo',
        'gpt-4',
        'gpt-4-turbo'
    ]

    selected_model = st.sidebar.selectbox(label='Selecione o modelo LLM', options=model_options)

question = st.chat_input('Como posso ajudar?')