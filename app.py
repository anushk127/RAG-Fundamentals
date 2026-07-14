import streamlit as st
import os
import shutil
import tempfile
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate

# Load environment variables (.env file containing MISTRAL_API_KEY)
load_dotenv()

# Application Page Configuration
st.set_page_config(page_title="RAG PDF Q&A Assistant", layout="wide", page_icon="📚")
st.title("📚 RAG PDF Q&A Assistant")

# Initialize persistent session states
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "processed_file" not in st.session_state:
    st.session_state.processed_file = None
if "messages" not in st.session_state:
    st.session_state.messages = []

# --- SIDEBAR: Document Ingestion ---
st.sidebar.header("1. Document Ingestion")
uploaded_file = st.sidebar.file_uploader("Upload your PDF document", type=["pdf"])

if uploaded_file:
    # Check if a new file has been uploaded compared to what is currently processed
    if st.session_state.processed_file != uploaded_file.name:
        with st.sidebar.spinner("Processing PDF and creating vector database..."):
            # Write uploaded file bytes to a temporary local file
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                tmp_path = tmp_file.name
            
            try:
                # Load and split PDF
                loader = PyPDFLoader(tmp_path)
                docs = loader.load()
                
                text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
                chunks = text_splitter.split_documents(docs)
                
                # Generate embeddings and build ChromaDB
                embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
                vectorstore = Chroma.from_documents(
                    documents=chunks,
                    embedding=embeddings,
                    persist_directory="chroma_db"
                )
                
                # Save to session state to prevent reprocessing on rerun
                st.session_state.vectorstore = vectorstore
                st.session_state.processed_file = uploaded_file.name
                st.sidebar.success(f"Successfully processed {len(chunks)} chunks!")
                
                # Clear chat history when a new document is loaded
                st.session_state.messages = []
                
            except Exception as e:
                st.sidebar.error(f"An error occurred: {e}")
            finally:
                # Safely delete the temporary file from the local environment
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
else:
    # Option to load a previously created database if no file is uploaded
    if os.path.exists("chroma_db") and st.session_state.vectorstore is None:
        if st.sidebar.button("Load Existing Database from Disk", use_container_width=True):
            with st.sidebar.spinner("Loading database..."):
                embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
                st.session_state.vectorstore = Chroma(persist_directory="chroma_db", embedding_function=embeddings)
                st.sidebar.success("Loaded existing database.")

# --- NEW: Delete Database Section ---
st.sidebar.markdown("---")
st.sidebar.header("Management")

if os.path.exists("chroma_db") or st.session_state.vectorstore is not None:
    if st.sidebar.button("🗑️ Delete & Reset Database", use_container_width=True, type="primary"):
        # 1. Clear references out of application memory
        st.session_state.vectorstore = None
        st.session_state.processed_file = None
        st.session_state.messages = []
        
        # 2. Delete physical folder from disk
        if os.path.exists("chroma_db"):
            try:
                shutil.rmtree("chroma_db")
                st.sidebar.success("Database folder deleted successfully!")
                st.rerun() # Refresh app to update UI state instantly
            except Exception as e:
                st.sidebar.error(f"Could not delete directory entirely: {e}. If files are locked, restart the application app and try again.")
else:
    st.sidebar.caption("No active database to delete.")


# --- MAIN INTERFACE: Chat Room ---
st.header("2. Chat with Document")

if st.session_state.vectorstore is not None:
    # Configure retriever from session state database
    retriever = st.session_state.vectorstore.as_retriever(
        search_type='mmr',
        search_kwargs={'k': 4, 'fetch_k': 10, 'lambda_mult': 0.5}
    )
    
    # Initialize the LLM and prompt template
    llm = ChatMistralAI(model="mistral-small-2506")
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a helpful AI assistant.\n\nUse ONLY the provided context to answer the question.\n\nIf the answer is not present in the context,\nsay: \"I could not find the answer in the document.\""
        ),
        (
            "human",
            "Context:\n{context}\n\nQuestion:\n{question}"
        )
    ])
    
    # Display message history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            
    # Handle user chat input
    if query := st.chat_input("Ask a question about your document..."):
        # Show user message instantly
        with st.chat_message("user"):
            st.markdown(query)
        st.session_state.messages.append({"role": "user", "content": query})
        
        # Generate answer from context
        with st.chat_message("assistant"):
            with st.spinner("Searching document & formulating response..."):
                # Retrieve matching chunks
                docs = retriever.invoke(query)
                context = "\n".join([doc.page_content for doc in docs])
                
                # Compile prompt template and generate LLM inference
                final_prompt = prompt.invoke({'context': context, 'question': query})
                response = llm.invoke(final_prompt)
                
                # Display target response
                st.markdown(response.content)
                
                # Dropdown element displaying source metadata
                with st.expander("View Reference Source Chunks"):
                    for idx, doc in enumerate(docs):
                        st.markdown(f"**Chunk {idx + 1}**")
                        st.caption(doc.page_content)
                        st.markdown("---")
                        
        st.session_state.messages.append({"role": "assistant", "content": response.content})
else:
    st.info("Please upload a PDF file using the sidebar panel to initialize the RAG application.")