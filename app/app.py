import streamlit as st
import os
import tempfile
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma 
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv

# Load environment variables (for local testing)
load_dotenv()

# --- Page Configuration ---
st.set_page_config(page_title="PDF RAG Assistant", page_icon="📄", layout="wide")
st.title("📄 Interactive PDF RAG Assistant")
st.markdown("Upload any PDF document to generate local embeddings and chat with its content.")

# --- Session State Initialization ---
# This keeps the chat history and the vector database active during the session
if "messages" not in st.session_state:
    st.session_state.messages = []
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

# --- Sidebar: Document Upload & Processing ---
with st.sidebar:
    st.header("1. Upload Document")
    uploaded_file = st.file_uploader("Upload a PDF file", type=["pdf"])
    
    # Process the file only if it's uploaded and hasn't been processed yet
    if uploaded_file is not None and st.session_state.vectorstore is None:
        with st.spinner("Processing PDF (Chunking & Embedding)..."):
            # Streamlit uploads files into memory; PyPDFLoader requires a file path.
            # We create a temporary file to bridge this gap.
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                tmp_file_path = tmp_file.name
            
            # Load and Split (Using your exact parameters)
            loader = PyPDFLoader(tmp_file_path)
            docs = loader.load()
            
            splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
            chunks = splitter.split_documents(docs)
            
            # Embed and store dynamically in-memory (no persist_directory)
            embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
            st.session_state.vectorstore = Chroma.from_documents(
                documents=chunks, 
                embedding=embedding_model
            )
            
            # Clean up the temporary file
            os.remove(tmp_file_path) 
            st.success("Document processed successfully! You can now ask questions.")

    elif st.session_state.vectorstore is not None:
        st.success("Active document loaded and ready.")
        if st.button("Clear Data & Upload New File"):
            st.session_state.vectorstore = None
            st.session_state.messages = []
            st.rerun()

# --- Main Interface: Chat History ---
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --- Main Interface: Chat Input & Retrieval ---
if query := st.chat_input("Ask a question based on the uploaded PDF..."):
    
    # 1. Display user query
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    # 2. Generate and display assistant response
    with st.chat_message("assistant"):
        if st.session_state.vectorstore is None:
            st.warning("Please upload a PDF document in the sidebar first!")
        else:
            with st.spinner("Searching document and generating answer..."):
                # Use your exact MMR retrieval logic
                retriever = st.session_state.vectorstore.as_retriever(
                    search_type="mmr",
                    search_kwargs={"k": 4, "fetch_k": 10, "lambda_mult": 0.5}
                )
                
                # Fetch relevant chunks
                docs = retriever.invoke(query)
                context = "\n\n".join([doc.page_content for doc in docs])
                
                # Set up Gemini (Using gemini-pro for maximum API key compatibility)
                llm = ChatGoogleGenerativeAI(model="gemini-4-hydrogen")
                
                # Apply your exact prompt structure
                prompt = ChatPromptTemplate.from_messages([
                    ("system", "You are a helpful AI assistant.\n\nUse ONLY the provided context to answer the question.\n\nIf the answer is not present in the context, say: 'I could not find the answer in the document.'"),
                    ("human", "Context:\n{context}\n\nQuestion:\n{question}")
                ])
                
                final_prompt = prompt.invoke({
                    "context": context,
                    "question": query
                })
                
                # Get response and render
                response = llm.invoke(final_prompt)
                
                # Extract clean text if LangChain returns a structured list/dictionary
                answer = response.content
                if isinstance(answer, list):
                    answer = answer[0].get("text", "")
                
                # Render the clean text
                st.markdown(answer)
                
                # Save to history
                st.session_state.messages.append({"role": "assistant", "content": answer})    