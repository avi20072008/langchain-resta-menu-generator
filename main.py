import streamlit as st
from app import sequential_chain

st.title("Restaurant Information Generator")

cuisine = st.sidebar.selectbox("Select a cuisine type:", ["Mexican","Italian", "Chinese", "Indian", "Thai", "French", "Japanese", "Mediterranean"])

if cuisine:
    # Call the LangChain API with the user input
    result = sequential_chain.invoke(cuisine)
    # Remove quotes and extra whitespace from the restaurant name
    restaurant_name = result["restaurant_name"].strip().strip('"')
    st.subheader(restaurant_name)
    st.write("Menu Items:", result["menu_items"])
