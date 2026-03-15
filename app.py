# This code demonstrates how to create a sequential chain using LangChain with the OpenAI LLM.

import os
from dotenv import load_dotenv
from langchain_openai import OpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableLambda, RunnableParallel

# Load environment variables from .env file
load_dotenv()

# Get the OpenAI API key from environment variables
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Validate that the API key is set
if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY environment variable is not set")

# Initialize the OpenAI LLM with gpt-3.5-turbo-instruct model
llm = OpenAI(model="gpt-3.5-turbo-instruct", temperature=0.9, api_key=OPENAI_API_KEY)

# Create a prompt template that accepts a cuisine variable
prompt_template_name = PromptTemplate(input_variables=["cuisine"], 
               template="I want to open a restaurant for {cuisine} food, suggest one good restaurant name?")

# Create a prompt template for generating menu items
prompt_template_menu = PromptTemplate(input_variables=["restaurant_name"], 
               template="Suggest some menu items for a restaurant named {restaurant_name}.")

# Create the first chain to generate restaurant name
name_chain = prompt_template_name | llm

# Create the second chain to generate menu items
menu_chain = prompt_template_menu | llm

# Create a sequential chain that passes output from first chain to second
# and returns both the restaurant name and menu items
sequential_chain = (
    {"cuisine": RunnablePassthrough()} 
    | name_chain 
    | RunnableParallel(
        restaurant_name=RunnablePassthrough(),
        menu_items=RunnableLambda(lambda name: {"restaurant_name": name}) | menu_chain
    )
)

# Only run the chain when this file is executed directly (not when imported)
if __name__ == "__main__":
    result = sequential_chain.invoke("Indian")
    print("Restaurant Name:", result["restaurant_name"])
    print("Menu Items:", result["menu_items"])
