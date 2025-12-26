import streamlit as st
import os
from dotenv import load_dotenv
from huggingface_hub import InferenceClient

# Import local logic (ensure brain.py is in the same folder)
from brain import process_pdf, create_vector_db

# Load environment variables
load_dotenv()

# Page Config
st.set_page_config(page_title="Smart Doc Q&A", page_icon="📘")

st.title("📘 Smart Document Q&A")
st.markdown("### Powered by Zephyr-7B (Free via Hugging Face)")

# --- Sidebar ---
with st.sidebar:
    st.header("1. Upload Document")
    uploaded_file = st.file_uploader("Upload your PDF", type="pdf")
    
    st.header("2. Settings")
    hf_token = st.text_input("HuggingFace Token", type="password")
    st.markdown("[Get Free Token Here](https://huggingface.co/settings/tokens)")

# --- Main Logic ---
if uploaded_file and hf_token:
    # 1. Save file locally
    temp_pdf = "temp.pdf"
    with open(temp_pdf, "wb") as f:
        f.write(uploaded_file.getbuffer())
    
    # 2. Process PDF (Only runs once)
    if "vector_db" not in st.session_state:
        with st.spinner("Processing PDF..."):
            try:
                splits = process_pdf(temp_pdf)
                vector_db = create_vector_db(splits)
                st.session_state.vector_db = vector_db
                st.success("PDF Processed Successfully!")
            except Exception as e:
                st.error(f"Error processing PDF: {e}")

    # 3. Chat Interface
    user_query = st.chat_input("Ask a question about the document...")
    
    if user_query:
        # Define the HuggingFace Inference Client
        client = InferenceClient(
            model="HuggingFaceH4/zephyr-7b-beta",
            token=hf_token,
        )

        # Retrieve relevant context
        retriever = st.session_state.vector_db.as_retriever(search_kwargs={"k": 3})
        relevant_docs = retriever.invoke(user_query)
        
        # Combine context
        context = "\n\n".join([doc.page_content for doc in relevant_docs])
        
        # Create prompt
        prompt = f"""Answer the question based ONLY on the following context:

Context:
{context}

Question: {user_query}

Answer:"""

        # Generate Answer
        with st.spinner("Thinking..."):
            try:
                response = ""
                for message in client.chat_completion(
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=512,
                    stream=True,
                ):
                    response += message.choices[0].delta.content or ""
                
                st.write("### Answer")
                st.write(response)

                # Show Context (Optional)
                with st.expander("View Source Context"):
                    for i, doc in enumerate(relevant_docs):
                        st.markdown(f"**Chunk {i+1}:**")
                        st.write(doc.page_content)
                        st.divider()
            except Exception as e:
                st.error(f"Error generating answer: {e}")

elif not hf_token:
    st.warning("Please enter your HuggingFace Token in the sidebar to start.")
elif not uploaded_file:
    st.info("Please upload a PDF document.")