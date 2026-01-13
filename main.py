import streamlit as st
import os
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings, ChatNVIDIA
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.chains import create_retrieval_chain
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv

# Load environment variables
load_dotenv()
os.environ['NVIDIA_API_KEY'] = os.getenv('NVIDIA_API_KEY')

# Load the NVIDIA LLM
llm = ChatNVIDIA(model="nvidia/nemotron-3-nano-30b-a3b")

# Define Streamlit app
st.title("PDF Q&A with NVIDIA LLM")

def vector_embedding():
    if "vectors" not in st.session_state:
        # Load Embeddings
        embeddings = NVIDIAEmbeddings()

        # Load and process the PDF
        loader = PyPDFLoader("llms_for_daicwoz.pdf")  # Replace with your file path
        docs = loader.load()

        # Split the content into chunks
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
        split_docs = splitter.split_documents(docs)

        # Create vector store
        vectorstore = FAISS.from_documents(split_docs, embeddings)

        # Store in session state
        st.session_state["vectors"] = vectorstore

# Run embedding setup
vector_embedding()

# Interface for user query
query = st.text_input("Ask a question based on the PDF:")

if query and "vectors" in st.session_state:
    retriever = st.session_state["vectors"].as_retriever()
    
    # Setup prompt + chain
    prompt = ChatPromptTemplate.from_template(
        "Answer the question based on the PDF:\n\n{context}\n\nQuestion: {input}"
    )
    document_chain = create_stuff_documents_chain(llm, prompt)
    retrieval_chain = create_retrieval_chain(retriever, document_chain)

    # Run the query
    response = retrieval_chain.invoke({"input": query})
    st.write("Answer:", response["answer"])
