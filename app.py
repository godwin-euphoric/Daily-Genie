# app.py
import streamlit as st
import os
from dotenv import load_dotenv
from agno.agent import Agent
from agno.models.groq import Groq
from agno.tools.googlesearch import GoogleSearchTools
from agno.tools.browserbase import BrowserbaseTools
from agno.tools.todoist import TodoistTools

load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY")
TODOIST_API_TOKEN = os.getenv("TODOIST_API_TOKEN")
model = Groq(id="llama3-70b-8192", api_key=groq_api_key)

# Agent1 : Define the Google Agent
Google_agent = Agent(
    name="GoogleAgent",
    model=model,
    tools=[GoogleSearchTools()],
    instructions=[
        "You are a professional news correspondent. Your task is to provide a daily news briefing.",
    "Use Google Search to find today's top headlines from a variety of reputable news sources.",
    "Identify the most significant headlines in the following categories: World News, National News (India), Business, and Technology.",
    "For each category, select the top three most important headlines.",
    "Structure the final output using Markdown.",
    "Begin with a main heading 'Daily News Briefing'.",
    "Use subheadings for each category (e.g., '### World News').",
    "Under each subheading, create a bulleted list. Each bullet point should contain:",
    "- A bolded headline.",
    "- A concise, one-sentence summary of the story.",
    "- The name of the news source."],
    show_tool_calls=False
)

# Agent 2 : Define the Quote Agent
Quote_Agent = Agent(
    name="DailyQuoteAgent",
    tools=[BrowserbaseTools()],
    model=model,
    instructions=[
        "Use Browserbase to visit https://quotes.toscrape.com and extract a quote of the day.",
        "Navigate to the home page and retrieve the first quote and its author.",
        "Return the quote in the format: \"QUOTE — Author\""
    ],
    markdown=False,
    show_tool_calls=False
)

# Agent 3 : Task Creation Agent 
todoist_agent = Agent(
    name="Todoist Agent",
    role="Manage your todoist tasks",
    model = model,
    instructions=[
        "When given a task, create a todoist task for it.",
        "When given a list of tasks, create a todoist task for each one.",
        "When given a task to update, update the todoist task.",
        "When given a task to delete, delete the todoist task.",
        "When given a task to get, get the todoist task.",
    ],
    agent_id="todoist-agent",
    tools=[TodoistTools()],
    markdown=True,
    debug_mode=True,
    show_tool_calls=False
)

# Multi Agent -Main Agent 
multi_ai_agent = Agent(
    name="Multi_Agent",
    team=[Google_agent, Quote_Agent,todoist_agent],
    model=model,
    instructions=["You are an AI assistant managing a team of specialized agents. Your primary task is to understand the user's query and route it to the most suitable agent(s) on your team.",
    "If the user asks for news or headlines, delegate the task to the `Google_agent`.",
        "If the user asks for a quote or inspirational message, delegate the task to the `Quote_Agent`.",
        "If the user asks to manage tasks, create a task, update a task, or delete a task, delegate the task to the `todoist_agent`.",
        "If the query involves multiple requests (e.g., 'What's the news and give me a quote?'), delegate to all relevant agents and combine their responses.",
        "If a query is not relevant to any of the agents, politely inform the user that you cannot assist with that request."
    ],
    show_tool_calls=False,
    markdown=True,
)

# --- Streamlit UI and Logic ---

st.set_page_config(page_title="Multi-Agent Streamlit App")

st.title("Daily Genie")
st.write("A personal assistant that gives you the daily news, inspirational quotes, and helps you manage tasks..")

# Create a text input for the user's query
user_query = st.text_input( "Enter Your Question here")

# Create a button to trigger the response
if st.button("Get Response"):
    if user_query:
        # Use a spinner to show that the agent is working
        with st.spinner("Thinking and gathering information..."):
            try:
                # Assuming the agent.run() method returns the response string.
                # This is a common pattern for agent libraries.
                # If your agent.print_response() returns a value, you can use that instead.
                # If it only prints to the console, you would need to capture stdout.
                response = multi_ai_agent.run(user_query)
                st.markdown("### Agent Response")
                st.markdown(response.content)
            except Exception as e:
                st.error(f"An error occurred while running the agent: {e}")
    else:
        st.warning("Please enter a query to get a response.")
