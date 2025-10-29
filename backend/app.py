from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from huggingface_hub import InferenceClient
import os
import json
import re
from typing import List, Optional
from dotenv import load_dotenv
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()

app = FastAPI(
    title="Personality Book Recommender API",
    description="Recommend books based on personality traits using Hugging Face",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configuration
HF_TOKEN = os.getenv("HF_TOKEN", "")

# Initialize Hugging Face client
try:
    client = InferenceClient(
        token=HF_TOKEN,
    )
    logger.info("Hugging Face InferenceClient initialized")
except Exception as e:
    logger.error(f"Failed to initialize Hugging Face client: {e}")
    client = None

class BookRecommendation(BaseModel):
    title: str
    author: str
    reason: str
    category: str

class RecommendationRequest(BaseModel):
    user_description: str
    mood: Optional[str] = None
    genre_filter: Optional[str] = None

class RecommendationResponse(BaseModel):
    recommendations: List[BookRecommendation]
    model: str
    success: bool

def get_system_prompt() -> str:
    return """You are a book recommendation expert. Given a user's personality and interests, suggest exactly 3 books.

Return ONLY a JSON array with this exact structure:
[
  {
    "title": "Book Title",
    "author": "Author Name",
    "reason": "One sentence explaining why this book matches the user's personality",
    "category": "Genre/Category"
  }
]

Return ONLY the JSON array, no additional text, no explanations, no markdown formatting."""

def get_fallback_recommendations(user_description: str) -> List[BookRecommendation]:
    """Provide intelligent fallback recommendations"""
    description_lower = user_description.lower()
    
    if any(word in description_lower for word in ['tech', 'programming', 'computer', 'code']):
        return [
            BookRecommendation(
                title="The Pragmatic Programmer",
                author="David Thomas & Andrew Hunt",
                reason="Your journey to mastery in software development",
                category="Programming"
            ),
            BookRecommendation(
                title="Clean Code",
                author="Robert C. Martin",
                reason="Essential handbook for agile software craftsmanship",
                category="Programming"
            ),
            BookRecommendation(
                title="The Phoenix Project",
                author="Gene Kim",
                reason="A novel about IT, DevOps, and helping your business win",
                category="Technology"
            )
        ]
    elif any(word in description_lower for word in ['science', 'nature', 'environment']):
        return [
            BookRecommendation(
                title="A Short History of Nearly Everything",
                author="Bill Bryson",
                reason="Accessible exploration of scientific discoveries",
                category="Science"
            ),
            BookRecommendation(
                title="The Immortal Life of Henrietta Lacks",
                author="Rebecca Skloot",
                reason="Story of medical ethics and scientific discovery",
                category="Science"
            ),
            BookRecommendation(
                title="The Sixth Extinction",
                author="Elizabeth Kolbert",
                reason="An unnatural history of biodiversity loss",
                category="Science"
            )
        ]
    elif any(word in description_lower for word in ['fiction', 'story', 'novel']):
        return [
            BookRecommendation(
                title="The Alchemist",
                author="Paulo Coelho",
                reason="Inspirational story about following your dreams",
                category="Fiction"
            ),
            BookRecommendation(
                title="Project Hail Mary",
                author="Andy Weir",
                reason="Gripping science fiction adventure story",
                category="Science Fiction"
            ),
            BookRecommendation(
                title="The Hobbit",
                author="J.R.R. Tolkien",
                reason="Classic fantasy adventure that started it all",
                category="Fantasy"
            )
        ]
    else:
        return [
            BookRecommendation(
                title="Atomic Habits",
                author="James Clear",
                reason="Practical guide to building good habits and breaking bad ones",
                category="Self-help"
            ),
            BookRecommendation(
                title="The Alchemist",
                author="Paulo Coelho",
                reason="Inspirational story about following your dreams",
                category="Fiction"
            ),
            BookRecommendation(
                title="Sapiens",
                author="Yuval Noah Harari",
                reason="Brief history of humankind and how we shaped the modern world",
                category="History"
            )
        ]

def parse_llm_response(content: str) -> List[BookRecommendation]:
    """Parse LLM response and extract book recommendations"""
    try:
        if not content:
            return []
            
        content = content.strip()
        logger.info(f"Parsing content: {content}")
        
        # Remove markdown code blocks if present
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0].strip()
        elif "```" in content:
            content = content.split("```")[1].split("```")[0].strip()
        
        # Extract JSON array using regex
        json_match = re.search(r'\[\s*\{.*?\}\s*\]', content, re.DOTALL)
        if json_match:
            json_str = json_match.group(0)
        else:
            # Try to find the first [ and last ]
            start = content.find('[')
            end = content.rfind(']') + 1
            if start != -1 and end != 0:
                json_str = content[start:end]
            else:
                return []
                
        recommendations_data = json.loads(json_str)
        
        recommendations = []
        for book_data in recommendations_data:
            if isinstance(book_data, dict):
                recommendations.append(BookRecommendation(
                    title=book_data.get('title', 'Unknown Title').strip(),
                    author=book_data.get('author', 'Unknown Author').strip(),
                    reason=book_data.get('reason', 'Matches your interests').strip(),
                    category=book_data.get('category', 'General').strip()
                ))
        
        return recommendations[:3]
        
    except (json.JSONDecodeError, ValueError, KeyError) as e:
        logger.warning(f"Failed to parse LLM response: {e}")
        logger.warning(f"Content that failed to parse: {content}")
        return []

@app.post("/recommend", response_model=RecommendationResponse)
async def recommend_books(request: RecommendationRequest):
    """Get book recommendations using Hugging Face InferenceClient"""
    if client is None:
        logger.warning("Hugging Face client not available, using fallback")
        return RecommendationResponse(
            recommendations=get_fallback_recommendations(request.user_description),
            model="fallback",
            success=True
        )
    
    try:
        # Build user prompt
        user_prompt = f"User description: {request.user_description}"
        if request.mood and request.mood != "Any":
            user_prompt += f"\nMood: {request.mood}"
        if request.genre_filter and request.genre_filter != "Any":
            user_prompt += f"\nGenre preference: {request.genre_filter}"

        logger.info(f"📨 Sending request to Hugging Face: {user_prompt}")

        # Use InferenceClient to generate response
        completion = client.chat.completions.create(
            model="openai/gpt-oss-120b",  # Use a reliable model
            messages=[
                {
                    "role": "system",
                    "content": get_system_prompt()
                },
                {
                    "role": "user", 
                    "content": user_prompt
                }
            ],
            max_tokens=500,
            temperature=0.7
        )

        content = completion.choices[0].message.content
        logger.info(f"📖 Received response from Hugging Face: {content}")

        # Parse recommendations
        recommendations = parse_llm_response(content)
        
        # Use fallback if parsing failed
        if not recommendations:
            logger.info("No valid recommendations parsed, using fallback")
            recommendations = get_fallback_recommendations(request.user_description)
        
        return RecommendationResponse(
            recommendations=recommendations,
            model="openai/gpt-oss-120b",
            success=True
        )

    except Exception as e:
        logger.error(f"Error generating recommendations: {e}")
        # Return fallback recommendations on error
        return RecommendationResponse(
            recommendations=get_fallback_recommendations(request.user_description),
            model="fallback",
            success=False
        )

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    if client is None:
        return {
            "status": "error", 
            "message": "Hugging Face client not connected",
            "token_configured": bool(HF_TOKEN)
        }
    
    return {
        "status": "healthy",
        "provider": "Hugging Face InferenceClient",
        "token_configured": bool(HF_TOKEN)
    }

@app.get("/")
async def root():
    return {
        "message": "Personality Book Recommender API", 
        "version": "1.0.0",
        "provider": "Hugging Face InferenceClient",
        "status": "running"
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
