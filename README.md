# Streamlit Chat Bot

Aplicação em **Streamlit** para chat com documentos usando **Python, LangChain e OpenAI**.

O projeto permite fazer upload de arquivos PDF, processá-los em chunks, armazenar os vetores localmente com **ChromaDB** e conversar com o conteúdo dos documentos em linguagem natural.

## Funcionalidades

- Upload de múltiplos arquivos PDF
- Processamento automático dos documentos
- Busca semântica com embeddings
- Respostas em linguagem natural com IA
- Histórico da conversa na sessão
- Seleção de modelo LLM na interface
- Persistência local dos vetores em banco Chroma

## Tecnologias utilizadas

- **Python**
- **Streamlit**
- **LangChain**
- **OpenAI API**
- **ChromaDB**
- **PyPDF**
- **python-decouple**
- **tempfile**

## Como funciona

1. O usuário envia um ou mais arquivos PDF.
2. O sistema extrai o conteúdo dos documentos.
3. O texto é dividido em chunks menores.
4. Os chunks são armazenados em um vetor local com Chroma.
5. O usuário faz perguntas no chat.
6. A aplicação busca o contexto mais relevante e gera a resposta com IA.

## Estrutura principal

- `app.py` — aplicação principal
- `requirements.txt` — dependências do projeto
- `ayrfrier_manual.pdf` — documento de apoio
- `laptop_manual.pdf` — documento de apoio
- `db/` — diretório de persistência do vetor Chroma

## Pré-requisitos

- Python 3.10 ou superior
- Chave de API da OpenAI

## Instalação

Clone o repositório:

```bash
git clone https://github.com/caugustoarruda/streamlit_chat_bot.git
cd streamlit_chat_bot
```

Crie e ative um ambiente virtual:
```bash
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
.venv\Scripts\activate     # Windows
```

Instale as dependências:
```bash
pip install -r requirements.txt
```
Configuração
Crie um arquivo .env na raiz do projeto e adicione sua chave da OpenAI:
```bash
OPENAI_API_KEY=sua_chave_aqui
```

Executando a aplicação
```bash
streamlit run app.py
```