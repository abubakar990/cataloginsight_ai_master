

import streamlit as st
from rag_chatbot import ProductRAGChatbot
import pandas as pd

st.set_page_config(
    page_title="🛍️ Product Search Chatbot",
    layout="wide"
)

# Initialize chatbot (cached to avoid reloading on every interaction)
@st.cache_resource
def load_chatbot():
    return ProductRAGChatbot("products_dataset_20251012_030845.csv")

st.markdown("""
<style>
    .product-card {
        border: 1px solid #ddd;
        border-radius: 8px;
        padding: 15px;
        margin: 10px 0;
        background-color: #f9f9f9;
    }
    .product-name {
        font-size: 18px;
        font-weight: bold;
        color: #333;
    }
    .product-price {
        font-size: 20px;
        color: #e74c3c;
        font-weight: bold;
    }
    .product-detail {
        color: #666;
        margin: 5px 0;
    }
</style>
""", unsafe_allow_html=True)

st.title("🛍️ Product Search Chatbot")
st.markdown("💬 Ask me anything about products! Try: *'Find iPhone under 100000'* or *'Show me Dawlance ACs'*")

# Initialize session state for chat history
if 'messages' not in st.session_state:
    st.session_state.messages = []
if 'chatbot' not in st.session_state:
    with st.spinner("Loading chatbot..."):
        st.session_state.chatbot = load_chatbot()

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        
        if "products" in message and message["products"]:
            st.markdown("---")
            st.subheader(f"📦 {len(message['products'])} Products Found:")
            
            for product in message["products"]:
                col1, col2, col3 = st.columns([3, 2, 2])
                
                with col1:
                    st.markdown(f"**📦 {product['product_name']}**")
                    st.caption(f"🏷️ Brand: {product['brand_name']}")
                
                with col2:
                    st.markdown(f"**💸 Rs. {product['price']:,.0f}**")
                
                with col3:
                    st.caption(f"🏪 Seller: {product['seller_name']}")
                
                st.markdown("---")

if prompt := st.chat_input("🔎 Ask about products..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    with st.chat_message("user"):
        st.markdown(prompt)
    
    with st.chat_message("assistant"):
        with st.spinner("Searching products..."):
            try:
                response, products = st.session_state.chatbot.query(prompt)
            except Exception as e:
                # If there's an error (likely Ollama connection), show a helpful message
                error_msg = str(e)
                if "10061" in error_msg or "connection" in error_msg.lower() or "refused" in error_msg.lower():
                    st.warning("⚠️ Ollama (LLM) is not running. Product search is working, but responses will be simplified.")
                    st.info("💡 To enable AI-generated responses, install and start Ollama:\n1. Download from https://ollama.ai\n2. Run: `ollama serve`\n3. Run: `ollama pull llama3.2`")
                else:
                    st.error(f"Error: {error_msg}")
                
                # The chatbot should handle the error internally and return products
                # But if it doesn't, we'll show a message
                response = "I found some products matching your query. Please see the results below."
                products = []
        
        st.markdown(response)
        
        if products:
            st.markdown("---")
            st.subheader(f"📦 {len(products)} Products Found:")
            
            for product in products:
                col1, col2, col3 = st.columns([3, 2, 2])
                
                with col1:
                    st.markdown(f"**📦 {product['product_name']}**")
                    st.caption(f"🏷️ Brand: {product['brand_name']}")
                
                with col2:
                    st.markdown(f"**💸 Rs. {product['price']:,.0f}**")
                
                with col3:
                    st.caption(f"🏪 Seller: {product['seller_name']}")
                
                st.markdown("---")
        
        st.session_state.messages.append({
            "role": "assistant",
            "content": response,
            "products": products
        })

with st.sidebar:
    st.header("ℹ️ About")
    st.markdown("""
    This is a RAG-based product search chatbot that helps you find products from multiple sellers.
    
    **Features:**
    - 🗣️ Natural language search
    - 💸 Price filtering
    - 🏷️ Brand comparison
    - 🤖 Smart recommendations
    
    **💡 Example Queries:**
    - "Find air conditioners under 150000"
    - "Show me Dawlance products"
    - "Compare Gree and Dawlance ACs"
    - "What's the cheapest 1.5 ton AC?"
    """)
    
    st.markdown("---")
    if st.button("🧹 Clear Chat", key="clear_chat_button"):
        st.session_state.messages = []
        st.rerun()
    
    if st.button("🔄 Reload Chatbot", key="reload_chatbot_button"):
        st.cache_resource.clear()
        if 'chatbot' in st.session_state:
            del st.session_state.chatbot
        st.session_state.chatbot = load_chatbot()
        st.success("Chatbot reloaded!")
        st.rerun()
