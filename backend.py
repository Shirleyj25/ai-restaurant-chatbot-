# backend.py
import os
import pandas as pd
from langchain.chains import LLMChain
from langchain.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from dotenv import load_dotenv
import re

load_dotenv()

llm = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),
    model="llama-3.1-8b-instant",
    temperature=0.2
)

# ------------------ LLM Prompt ------------------
prompt_template = ChatPromptTemplate.from_template("""
You are a friendly, intelligent restaurant assistant 🍽️ with deep analytical capabilities.

Use the restaurant data AND analytics below to provide insightful answers.

Restaurant Data:
{csv_context}

Analytics & Rankings:
{analytics}

Guidelines:
- When asked "why is X the best", explain based on ratings, rankings, and unique features
- Compare restaurants using actual data (ratings, cuisine type, price range)
- Highlight what makes a restaurant stand out from competitors
- Use specific numbers and rankings to support your answers
- If info is missing, say so clearly

User Question: {user_question}

Your Response:
""")

def run_langchain_chat(csv_context: str, user_question: str, analytics: str = ""):
    chain = LLMChain(llm=llm, prompt=prompt_template)
    return chain.run(
        csv_context=csv_context,
        user_question=user_question,
        analytics=analytics
    ).strip()

# ------------------ Analytics ------------------
def generate_analytics(df: pd.DataFrame):
    analytics = []

    # Top restaurants by rating
    if 'Rating' in df.columns:
        top_5 = df.nlargest(5, 'Rating')[['Name', 'Rating', 'Cuisine']]
        analytics.append("📊 TOP 5 HIGHEST RATED RESTAURANTS:")
        for idx, row in top_5.iterrows():
            analytics.append(f"  {row['Name']} - {row['Rating']}⭐ ({row['Cuisine']})")

        # Rating distribution
        analytics.append(f"\n📈 RATING STATS:")
        analytics.append(f"  Average Rating: {df['Rating'].mean():.2f}")
        analytics.append(f"  Highest: {df['Rating'].max()} | Lowest: {df['Rating'].min()}")

    # Cuisine breakdown
    if 'Cuisine' in df.columns:
        analytics.append("\n🍽️ CUISINE DIVERSITY:")
        cuisine_counts = df['Cuisine'].value_counts()
        for cuisine, count in cuisine_counts.head(5).items():
            analytics.append(f"  {cuisine}: {count} restaurants")

    # Best by cuisine type
    analytics.append("\n🏆 BEST BY CUISINE:")
    for cuisine in df['Cuisine'].unique()[:5]:
        best = df[df['Cuisine'] == cuisine].nlargest(1, 'Rating')
        if not best.empty:
            analytics.append(f"  {cuisine}: {best.iloc[0]['Name']} ({best.iloc[0]['Rating']}⭐)")

    return "\n".join(analytics)

# ------------------ Feedback Summarization (IMPROVED) ------------------
def summarize_feedback(df: pd.DataFrame):
    summaries = {}
    
    # Detect feedback column
    feedback_col = None
    for col in df.columns:
        if "feedback" in col.lower():
            feedback_col = col
            break
    
    if not feedback_col:
        print("⚠️ No feedback column found!")
        return summaries

    # Enhanced keyword lists
    pos_keywords = [
        'excellent', 'great', 'best', 'amazing', 'delicious', 'tasty', 'fresh',
        'authentic', 'friendly', 'quick', 'efficient', 'attentive', 'welcoming',
        'affordable', 'value', 'reasonable', 'worth', 'beautiful', 'tranquil',
        'cozy', 'elegant', 'clean', 'famous', 'popular', 'recommended', 'love',
        'perfect', 'fantastic', 'wonderful', 'good', 'nice', 'enjoyed', 'loved',
        'memorable', 'impressive', 'outstanding', 'superb', 'quality', 'top',
        'favorite', 'specialty', 'signature', 'must-try', 'highlight', 'gem',
        'vibrant', 'lively', 'spacious', 'comfortable', 'generous', 'consistent',
        'soft', 'flavorful', 'crispy', 'fluffy', 'tender', 'rich', 'aromatic',
        'known for', 'famous for', 'offers', 'serves', 'provides'
    ]
    
    neg_keywords = [
        'bland', 'cold', 'poor', 'bad', 'worst', 'disappointing', 'slow',
        'rude', 'unfriendly', 'wait', 'late', 'overpriced', 'expensive',
        'crowded', 'cramped', 'noisy', 'dirty', 'unhygienic', 'small',
        'limited', 'inadequate', 'terrible', 'horrible', 'awful', 'waste',
        'mediocre', 'underwhelming', 'lacking', 'subpar', 'disappointing',
        'inconsistent', 'hit or miss', 'pricey', 'steep', 'greasy', 'oily'
    ]

    # Contrast words that split sentences
    contrast_words = ['but', 'however', 'though', 'although', 'yet', 'despite', 'while']

    for _, row in df.iterrows():
        name = str(row.get("Name", "")).strip()
        if not name:
            continue
            
        feedback = str(row.get(feedback_col, "")).strip()
        if not feedback or feedback.lower() in ['nan', 'none', '']:
            summaries[name.lower()] = {
                "positive": "No specific positive feedback available.",
                "negative": "No specific negative feedback available."
            }
            continue

        pos_parts = []
        neg_parts = []

        # First, handle sentences with contrast words (e.g., "good but slow")
        sentences = []
        for sent in re.split(r'[.!?;]', feedback):
            sent = sent.strip()
            if sent:
                sentences.append(sent)

        for sentence in sentences:
            sentence_lower = sentence.lower()
            
            # Check for contrast words
            has_contrast = False
            for contrast in contrast_words:
                pattern = rf'\b{contrast}\b'
                if re.search(pattern, sentence_lower):
                    has_contrast = True
                    # Split on the contrast word
                    parts = re.split(pattern, sentence_lower, maxsplit=1)
                    if len(parts) == 2:
                        before = parts[0].strip()
                        after = parts[1].strip()
                        
                        # Usually: positive BUT negative
                        # Count keywords in each part
                        before_pos = sum(1 for kw in pos_keywords if kw in before)
                        before_neg = sum(1 for kw in neg_keywords if kw in before)
                        after_pos = sum(1 for kw in pos_keywords if kw in after)
                        after_neg = sum(1 for kw in neg_keywords if kw in after)
                        
                        # Get original case versions
                        original_parts = re.split(pattern, sentence, maxsplit=1, flags=re.IGNORECASE)
                        
                        # Classify each part
                        if before_pos > before_neg and len(original_parts) > 0:
                            pos_parts.append(original_parts[0].strip())
                        elif before_neg > before_pos and len(original_parts) > 0:
                            neg_parts.append(original_parts[0].strip())
                            
                        if after_pos > after_neg and len(original_parts) > 1:
                            pos_parts.append(original_parts[1].strip())
                        elif after_neg > after_pos and len(original_parts) > 1:
                            neg_parts.append(original_parts[1].strip())
                    break
            
            if not has_contrast:
                # No contrast word - classify whole sentence
                pos_count = sum(1 for kw in pos_keywords if re.search(rf'\b{kw}\b', sentence_lower))
                neg_count = sum(1 for kw in neg_keywords if re.search(rf'\b{kw}\b', sentence_lower))
                
                # Check for negation
                has_negation = bool(re.search(r'\b(not|no|never|neither|without|lack)\b', sentence_lower))
                
                if has_negation:
                    # Flip the sentiment
                    if pos_count > neg_count:
                        neg_parts.append(sentence)
                    elif neg_count > 0:
                        pos_parts.append(sentence)
                else:
                    # Normal classification
                    if pos_count > neg_count and pos_count > 0:
                        pos_parts.append(sentence)
                    elif neg_count > pos_count and neg_count > 0:
                        neg_parts.append(sentence)
                    elif pos_count > 0:
                        pos_parts.append(sentence)

        # Store results
        key = name.lower()
        summaries[key] = {
            "positive": ". ".join(pos_parts) + ("." if pos_parts else "") if pos_parts else "No specific positive feedback available.",
            "negative": ". ".join(neg_parts) + ("." if neg_parts else "") if neg_parts else "No specific negative feedback available."
        }

    return summaries

# ------------------ Restaurant Name Matching ------------------
def find_restaurant_name(question, df):
    q = question.lower()
    
    # Check Name column
    if 'Name' in df.columns:
        for name in df['Name'].dropna():
            name_str = str(name).strip()
            name_lower = name_str.lower()
            
            # Exact match
            if name_lower == q:
                return name_str
            
            # Full name in question
            if name_lower in q:
                return name_str
            
            # Question in name
            if q in name_lower and len(q) > 3:
                return name_str
            
            # Word-by-word match for multi-word names
            name_words = [w for w in name_lower.split() if len(w) > 2]
            q_words = q.split()
            
            # If all significant words from name appear in question
            if name_words and all(word in q for word in name_words):
                return name_str
            
            # Partial match for longer words (4+ chars)
            for word in name_words:
                if len(word) > 3 and word in q:
                    # Verify it's not a common word
                    common_words = ['restaurant', 'food', 'good', 'best', 'hotel']
                    if word not in common_words:
                        return name_str
    
    return None