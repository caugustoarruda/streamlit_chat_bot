import streamlit as st
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.utilities.sql_database import SQLDatabase
from langchain_community.agent_toolkits.sql.toolkit import SQLDatabaseToolkit
from langchain.agents import create_react_agent, AgentExecutor
from langchain.prompts import PromptTemplate
from langchain import hub
import tempfile
import os
from langchain_chroma import Chroma

from decouple import config
os.environ['OPENAI_API_KEY'] = config('OPENAI_API_KEY')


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

# check if bd exists(RAG)
def load_existing_vector_store():
    if os.path.exists(os.path.join(persist_directory)):
        vector_store = Chroma(persist_directory=persist_directory, embedding_function=OpenAIEmbeddings())
        return vector_store
    return None


def add_to_vector_store(chunks, vector_store=None):
    if vector_store:
        vector_store.add_documents(chunks)
    else:
        vector_store = Chroma.from_documents(documents=chunks, embedding=OpenAIEmbeddings(), persist_directory=persist_directory)
    return vector_store

vector_store = load_existing_vector_store()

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
        # print(uploaded_files[0].name)
        with st.spinner('Processando documentos...'):
            all_chuncks = []
            for uploaded_file in uploaded_files:
                # chunck file
                chunks = process_pdf(file=uploaded_file)
                all_chuncks.extend(chunks)
            vector_store = add_to_vector_store(chunks=all_chuncks, vector_store=vector_store)

    model_options = [
        'gpt-3.5-turbo',
        'gpt-4',
        'gpt-4-turbo'
    ]

    selected_model = st.sidebar.selectbox(label='Selecione o modelo LLM', options=model_options)

# checking session massage
if 'messages' not in st.session_state:
    st.session_state['messages'] = []

question = st.chat_input('Como posso ajudar?')

if vector_store and question:
    # looping messages
    for message in st.session_state.messages:
        st.chat_message(message.get('role')).write(message.get('content'))

    st.chat_message('user').write(question)
    # adding session messages form user
    st.session_state.messages.append({'role': 'user', 'content': question})