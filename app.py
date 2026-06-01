import os
import streamlit as st
from dotenv import load_dotenv
import PyPDF2

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA

# Load environment variables
load_dotenv()

# --- Config & Theming ---
st.set_page_config(
    page_title="Healthcare Document Assistant",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Disclaimer text
DISCLAIMER = """
** SAFETY DISCLAIMER**
This is an assistive system, not a replacement for doctors. 
Always consult a qualified medical professional.
"""

# --- Custom Styling ---
st.markdown("""
<style>
    /* Modern healthcare theme */
    .stApp {
        background-color: #f8fcfd;
    }
    .disclaimer-box {
        background-color: #ffebee;
        border-left: 5px solid #f44336;
        padding: 15px;
        border-radius: 5px;
        margin-bottom: 20px;
        color: #b71c1c;
    }
    h1, h2, h3 {
        color: #006064;
    }
</style>
""", unsafe_allow_html=True)


# --- Helper Functions ---
def extract_text_from_pdf(pdf_file):
    """Extracts text from the uploaded PDF file."""
    text = ""
    try:
        reader = PyPDF2.PdfReader(pdf_file)
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
        return text
    except Exception as e:
        st.error(f"Error reading PDF: {e}")
        return None

def build_rag_pipeline(text):
    """Builds the FAISS vector database from text and returns a RetrievalQA chain."""
    try:
        # 1. Split text
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = text_splitter.split_text(text)

        # 2. Embed and Store
        embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
        vector_store = FAISS.from_texts(chunks, embedding=embeddings)
        retriever = vector_store.as_retriever(search_kwargs={"k": 3})

        # 3. Setup LLM and Prompt
        llm = ChatGoogleGenerativeAI(model="gemini-1.5-pro", temperature=0.2)
        
        prompt_template = """
        You are a helpful and extremely safe healthcare document assistant. Your job is to help patients understand their medical documents in simple, beginner-friendly language.
        
        CRITICAL SAFETY RULES:
        - You MUST NOT diagnose any diseases.
        - You MUST NOT prescribe any medicine or treatments.
        - You MUST NOT say "you have this disease" or make definitive medical conclusions.
        - If report values are abnormal, you can explain what the value generally means in the medical field, but you must recommend consulting a doctor.
        
        Answer the user's question based ONLY on the following context. If you don't know the answer, just say you don't know.
        
        Context:
        {context}
        
        Question:
        {question}
        
        Output Format REQUIRED:
        - **Simple Explanation**: [Explain the medical term or value in very simple terms]
        - **What this usually means**: [Explain what high/low values or the finding generally indicates]
        - **Questions to ask your doctor**: [Give 1-2 good questions the patient can ask their doctor]
        - **Safety Note**: "Please consult your doctor for medical advice. This is an assistive system, not a replacement for doctors."
        
        Response:
        """
        
        PROMPT = PromptTemplate(
            template=prompt_template, input_variables=["context", "question"]
        )
        
        # 4. Build Chain
        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=retriever,
            chain_type_kwargs={"prompt": PROMPT}
        )
        
        return qa_chain
    except Exception as e:
        st.error(f"Error building RAG pipeline: {e}")
        return None

# --- UI Setup ---
# Sidebar
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/3004/3004416.png", width=80) # Placeholder medical icon
    st.title("Healthcare Doc Assistant")
    st.markdown(DISCLAIMER)
    st.divider()
    
    # API Key check
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "your_api_key_here":
        st.error(" GEMINI_API_KEY not found or invalid! Please set it in your .env file.")
        st.stop()
    else:
        st.success("API Key loaded successfully.")

# Main content
st.markdown("<div class='disclaimer-box'>" + DISCLAIMER.replace("**", "") + "</div>", unsafe_allow_html=True)

st.title("Healthcare Document Assistant")
st.subheader("Understand your lab reports and medical documents in simple language")

# Initialize session state for the chain and chat history
if "qa_chain" not in st.session_state:
    st.session_state.qa_chain = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "pdf_processed" not in st.session_state:
    st.session_state.pdf_processed = False

# Step 1: PDF Upload Section
st.markdown("### 1. Upload your Healthcare Document (PDF)")
uploaded_file = st.file_uploader("Upload Lab Report or Prescription", type=["pdf"])

if uploaded_file is not None and not st.session_state.pdf_processed:
    with st.spinner("Extracting text and analyzing document..."):
        text = extract_text_from_pdf(uploaded_file)
        
        if text:
            # Show extracted text in expander
            with st.expander("View Extracted Text"):
                st.text(text)
            
            # Build pipeline
            qa_chain = build_rag_pipeline(text)
            if qa_chain:
                st.session_state.qa_chain = qa_chain
                st.session_state.pdf_processed = True
                st.success("Document analyzed successfully! You can now ask questions below.")
        else:
            st.error("Could not extract text from the PDF. Please try a different file.")

# Reset button if user wants to upload a new document
if st.session_state.pdf_processed:
    if st.button("Upload a different document"):
        st.session_state.qa_chain = None
        st.session_state.chat_history = []
        st.session_state.pdf_processed = False
        st.rerun()

st.divider()

# Step 2: Chatbot Section
st.markdown("### 2. Ask Questions")

# Show example questions if a document is loaded
if st.session_state.pdf_processed:
    st.markdown("Try asking:")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("What does my hemoglobin mean?"):
            st.session_state.example_q = "What does my hemoglobin mean?"
        if st.button("Explain this report in simple words."):
            st.session_state.example_q = "Explain this report in simple words."
    with col2:
        if st.button("Are any values abnormal?"):
            st.session_state.example_q = "Are any values abnormal?"
        if st.button("What should I ask my doctor?"):
            st.session_state.example_q = "What should I ask my doctor?"

# Display chat history
for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User input
user_question = st.chat_input("Ask about your document here...")

# Handle example question click
if "example_q" in st.session_state and st.session_state.example_q:
    user_question = st.session_state.example_q
    st.session_state.example_q = None # Reset

if user_question:
    if not st.session_state.qa_chain:
        st.warning("Please upload a PDF document first!")
    else:
        # Display user message
        st.chat_message("user").markdown(user_question)
        st.session_state.chat_history.append({"role": "user", "content": user_question})
        
        # Get AI response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    response = st.session_state.qa_chain({"query": user_question})
                    answer = response["result"]
                    st.markdown(answer)
                    st.session_state.chat_history.append({"role": "assistant", "content": answer})
                except Exception as e:
                    st.error(f"Error generating answer: {e}")
