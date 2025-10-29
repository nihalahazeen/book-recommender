import streamlit as st
import requests
import os
from typing import Dict, Any
from dotenv import load_dotenv
import time

load_dotenv()

# Configuration
BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

# Page configuration
st.set_page_config(
    page_title="Personality Book Recommender",
    page_icon=":books:",
    layout="centered",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f1f1f;
        text-align: center;
        margin-bottom: 2rem;
    }
    .book-card {
        padding: 1.5rem;
        border-radius: 12px;
        border-left: 5px solid #4CAF50;
        background-color: #f8f9fa;
        margin: 1rem 0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .book-title {
        font-size: 1.3rem;
        font-weight: bold;
        color: #1f1f1f;
        margin-bottom: 0.5rem;
    }
    .book-author {
        font-style: italic;
        color: #666;
        margin-bottom: 0.5rem;
    }
    .book-reason {
        color: #444;
        margin: 0.8rem 0;
        line-height: 1.5;
    }
    .book-category {
        display: inline-block;
        background-color: #4CAF50;
        color: white;
        padding: 0.3rem 0.8rem;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 500;
    }
    .stSpinner > div {
        text-align: center;
        align-items: center;
    }
</style>
""", unsafe_allow_html=True)

def check_backend_health() -> bool:
    """Check if backend is available"""
    try:
        response = requests.get(f"{BACKEND_URL}/health", timeout=10)
        return response.status_code == 200
    except:
        return False

def get_recommendations(user_description: str, mood: str, genre_filter: str) -> Dict[str, Any]:
    """Get book recommendations from backend with longer timeout"""
    try:
        response = requests.post(
            f"{BACKEND_URL}/recommend",
            json={
                "user_description": user_description,
                "mood": mood if mood != "Any" else None,
                "genre_filter": genre_filter if genre_filter != "Any" else None
            },
            timeout=60  # Increased timeout to 60 seconds
        )
        
        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"Backend error: {response.status_code}")
            return None
    except requests.exceptions.Timeout:
        st.error("Request timed out. The model is taking too long to respond. Try a smaller description or different model.")
        return None
    except requests.exceptions.RequestException as e:
        st.error(f"Could not connect to the recommendation service: {e}")
        return None

def display_book_card(book: Dict, index: int):
    """Display a book recommendation card"""
    with st.container():
        st.markdown(f"""
        <div class="book-card">
            <div class="book-title">{book['title']}</div>
            <div class="book-author">by {book['author']}</div>
            <div class="book-reason">{book['reason']}</div>
            <span class="book-category">{book['category']}</span>
        </div>
        """, unsafe_allow_html=True)

def main():
    # Header
    st.markdown('<div class="main-header">Personality Book Recommender</div>', unsafe_allow_html=True)
    st.markdown("""
    <div style='text-align: center; color: #666; margin-bottom: 2rem;'>
    Tell me about your personality, interests, or current mood, and I'll recommend books that match you perfectly!
    </div>
    """, unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.header("Settings")
        
        # Backend health check
        if check_backend_health():
            st.success("✅ Backend connected")
        else:
            st.error("❌ Backend not available")
            st.info("Make sure the backend is running on port 8000")
        
        st.markdown("---")
        st.header("💡 Examples")
        st.markdown("""
        Try these examples:
        - *I'm an introvert who loves technology and quiet evenings*
        - *I enjoy adventure stories and learning about different cultures*
        - *I'm a creative person looking for inspiration*
        - *I love science fiction and philosophical discussions*
        """)

    # Main content
    col1, col2 = st.columns([2, 1])
    
    with col1:
        user_description = st.text_area(
            "**Describe yourself or your current mood:**",
            placeholder="e.g., I'm an ambitious person who loves science and self-improvement, looking for something inspiring to read...",
            height=100,  # Reduced height
            max_chars=300,  # Limit input length
            help="Keep your description concise for faster responses"
        )
    
    with col2:
        mood = st.selectbox(
            "**Current mood:**",
            ["Any", "Relaxing", "Motivating", "Adventurous", "Thought-provoking", "Emotional", "Inspiring"]
        )
        
        genre_filter = st.selectbox(
            "**Genre preference:**",
            ["Any", "Fiction", "Non-fiction", "Self-help", "Science", "Philosophy", "Technology", "Fantasy", "Mystery"]
        )
    
    # Recommendation button
    if st.button("🎯 Get Personalized Recommendations", type="primary", use_container_width=True):
        if user_description.strip():
            # Show progress with estimated time
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            for i in range(5):
                progress_bar.progress((i + 1) * 20)
                status_text.text(f"Processing... {((i + 1) * 20)}%")
                time.sleep(1)  # Simulate progress
            
            status_text.text("Getting recommendations from AI...")
            
            result = get_recommendations(user_description, mood, genre_filter)
            
            progress_bar.empty()
            status_text.empty()
            
            if result:
                if result.get('success', False):
                    st.success(f"✅ Found {len(result['recommendations'])} personalized recommendations for you!")
                    
                    # Display recommendations
                    st.subheader("📖 Your Personalized Book Recommendations")
                    
                    for i, book in enumerate(result['recommendations'], 1):
                        display_book_card(book, i)
                    
                    # Model info
                    st.caption(f"*Recommendations generated using {result.get('model', 'local AI')}*")
                    
                    # Regenerate button
                    if st.button("🔄 Get Different Recommendations", use_container_width=True):
                        st.rerun()
                else:
                    st.warning("⚠️ Using fallback recommendations (AI service unavailable)")
                    
                    # Display fallback recommendations
                    for i, book in enumerate(result['recommendations'], 1):
                        display_book_card(book, i)
        else:
            st.warning("Please describe yourself to get recommendations!")

if __name__ == "__main__":
    main()
