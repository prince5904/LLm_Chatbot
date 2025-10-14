import streamlit as st
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.llms import Ollama
import os
from dotenv import load_dotenv

load_dotenv()

os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGCHAIN_API_KEY", "")
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"] = "Simple Q&A Chatbot With Ollama"

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. Please respond clearly to user queries."),
    ("user", "Question: {question}")
])

def generate_response(question, llm_name, temperature, max_tokens):
    llm = Ollama(model=llm_name)
    output_parser = StrOutputParser()
    chain = prompt | llm | output_parser
    answer = chain.invoke({'question': question})
    return answer

st.title("Enhanced Q&A Chatbot with Ollama")

llm_name = st.sidebar.selectbox("Select Open Source Model", ["gemma2", "llama3", "mistral"])
temperature = st.sidebar.slider("Temperature", min_value=0.0, max_value=1.0, value=0.7)
max_tokens = st.sidebar.slider("Max Tokens", min_value=50, max_value=300, value=150)

st.write("Go ahead and ask any question")
user_input = st.text_input("You:")

if user_input:
    try:
        response = generate_response(user_input, llm_name, temperature, max_tokens)
        st.success(response)
    except Exception as e:
        st.error(f"Error: {str(e)}")
else:
    st.info("Please provide a user input.")
