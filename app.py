# app.py (Streamlit)
import streamlit as st
import pandas as pd
from backend import run_langchain_chat, summarize_feedback, find_restaurant_name, generate_analytics

st.set_page_config(page_title="🍽️ AI Restaurant Chatbot", layout="wide")
st.title("🤖 AI Restaurant Chatbot")

with st.sidebar:
    st.header("📁 Upload Restaurant CSV")
    uploaded_file = st.file_uploader("Upload your restaurant CSV", type=["csv"])
    st.markdown("---")
    st.markdown("### 💡 Example Queries")
    st.code("""Why is Rim Naam the best?
Compare top 3 restaurants
What makes Truffles special?
Best South Indian restaurant
MTR vs CTR comparison
Veena Stores positives
Kudla negatives
Truffles improvements""")

if uploaded_file:
    try:
        df = pd.read_csv(uploaded_file)
        df.columns = df.columns.str.strip()
        
        # Validate required columns
        if 'Name' not in df.columns:
            st.error("❌ CSV must contain a 'Name' column!")
            st.stop()

        # Initialize session state variables
        if "analytics" not in st.session_state:
            with st.spinner("Generating analytics..."):
                st.session_state.analytics = generate_analytics(df)

        # Feedback summary
        if "feedback_summary" not in st.session_state:
            with st.spinner("Analyzing feedback..."):
                st.session_state.feedback_summary = summarize_feedback(df)

        # CSV context for LLM
        if "csv_context" not in st.session_state:
            summaries = st.session_state.feedback_summary
            csv_context = ""
            for _, row in df.iterrows():
                name = str(row.get("Name", "")).strip()
                if not name:
                    continue
                key = name.lower()
                csv_context += f"""
Restaurant: {name}
Address: {row.get('Address', 'Unknown')}
Rating: {row.get('Rating', 'Unknown')}
Cuisine: {row.get('Cuisine', 'Unknown')}
Positive Feedback: {summaries.get(key, {}).get('positive', 'No positive feedback')}
Negative Feedback: {summaries.get(key, {}).get('negative', 'No negative feedback')}
---"""
            st.session_state.csv_context = csv_context

        # Chat history
        if "messages" not in st.session_state:
            st.session_state.messages = [
                {"role": "assistant", "content": "Hi 👋! I'm your restaurant analytics assistant. I can compare restaurants, explain rankings, and provide insights. What would you like to know?"}
            ]

        # Display chat messages
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        # User input
        if prompt := st.chat_input("Type your question here..."):
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            # Find restaurant name in question
            restaurant = find_restaurant_name(prompt, df)
            answer = None
            prompt_lower = prompt.lower()

            # Handle greetings
            greetings = ["hi", "hello", "hey", "hola", "good morning", "good evening", "good afternoon", "greetings"]
            smalltalk = ["how are you", "thank you", "thanks", "what's up", "sup", "wassup", "how's it going"]

            # Only respond to greetings if they're standalone (not part of a longer question)
            if not restaurant and any(prompt_lower.strip() == greet or prompt_lower.strip() == greet + "!" for greet in greetings):
                answer = "Hi there! 👋 How can I help you today? Feel free to ask about any restaurant!"
            elif not restaurant and any(stk in prompt_lower for stk in smalltalk):
                answer = "I'm doing great, thanks for asking! 😊 How can I assist you with restaurant info?"

            # Restaurant-specific queries
            if not answer and restaurant:
                key = restaurant.lower()
                summaries = st.session_state.feedback_summary

                # Check if restaurant exists in summaries
                if key not in summaries:
                    answer = f"Sorry, I couldn't find detailed feedback for '{restaurant}'. Please check the restaurant name."
                else:
                    # Positive feedback query
                    if any(word in prompt_lower for word in ['positive', 'positives', 'good things', 'good', 'strengths', 'pros', 'highlights', 'what is good', 'why good']):
                        pos_feedback = summaries[key].get('positive', 'No positive feedback available.')
                        answer = f"✅ **Positive Feedback for {restaurant}:**\n\n{pos_feedback}"
                    
                    # Negative feedback query
                    elif any(word in prompt_lower for word in ['negative', 'negatives', 'bad', 'weaknesses', 'cons', 'issues', 'problems', 'improve', 'improvement', 'improvements', 'concerns', 'what is bad', 'why bad']):
                        neg_feedback = summaries[key].get('negative', 'No negative feedback available.')
                        if neg_feedback == "No specific negative feedback available.":
                            answer = f"✅ **Great news about {restaurant}!**\n\nThere's no specific negative feedback reported. Customers seem satisfied overall!"
                        else:
                            answer = f"⚠️ **Negative Feedback for {restaurant}:**\n\n{neg_feedback}\n\n💡 **Suggestions:** Address these issues to improve customer satisfaction."
                    
                    # General info about restaurant
                    elif any(phrase in prompt_lower for phrase in ['tell me about', 'details', 'about', 'info', 'information', 'describe', 'what is']):
                        restaurant_row = df[df['Name'].str.lower() == key]
                        if not restaurant_row.empty:
                            row = restaurant_row.iloc[0]
                            rank = (df['Rating'] > row['Rating']).sum() + 1
                            total = len(df)
                            answer = f"""
📍 **{restaurant}**
🏆 Rank: #{rank} out of {total} restaurants
⭐ Rating: {row.get('Rating', 'Unknown')}
🏠 Address: {row.get('Address', 'Unknown')}
🍽️ Cuisine: {row.get('Cuisine', 'Unknown')}

✅ **Positive Feedback:** {summaries[key].get('positive', 'No positive feedback')}

⚠️ **Negative Feedback:** {summaries[key].get('negative', 'No negative feedback')}
"""

            # If no specific answer yet, use LLM
            if not answer:
                with st.spinner("Thinking..."):
                    try:
                        answer = run_langchain_chat(
                            csv_context=st.session_state.csv_context,
                            user_question=prompt,
                            analytics=st.session_state.analytics
                        )
                    except Exception as e:
                        answer = f"⚠️ Sorry, I encountered an error: {str(e)}\n\nPlease try rephrasing your question."

            # Display assistant reply
            st.session_state.messages.append({"role": "assistant", "content": answer})
            with st.chat_message("assistant"):
                st.markdown(answer)

        # Sidebar clear chat button
        with st.sidebar:
            if st.button("🗑️ Clear Chat"):
                st.session_state.messages = [
                    {"role": "assistant", "content": "Hi 👋! I'm your restaurant analytics assistant. What would you like to know?"}
                ]
                st.rerun()
                
    except Exception as e:
        st.error(f"❌ Error loading CSV: {str(e)}")
        st.info("Please make sure your CSV has the required columns: Name, Rating, Cuisine, Address, and a Feedback column.")
        
else:
    st.info("👈 Upload a CSV file to start chatting with your restaurant assistant!")