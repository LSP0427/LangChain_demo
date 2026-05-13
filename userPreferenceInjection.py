from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import AgentState, before_model
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv()

PREFERENCES_FILE = "UserPreferences.md"

@before_model
def inject_user_preferences(state: AgentState, runtime) -> dict:
    """Read user preferences from a .md file and inject them before each LLM call."""

    with open(PREFERENCES_FILE, "r") as f:
        preferences = f.read().strip()

    preference_message = HumanMessage(
        content=f"Always follow these preferences when responding:\n{preferences}"
    )

    return {"messages": [preference_message]}

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

agent = create_agent(
    model=llm,
    system_prompt="You are a helpful assistant.",
    middleware=[inject_user_preferences],
    checkpointer=InMemorySaver(),
)

config = {"configurable": {"thread_id": "conversation_1"}}
parser = StrOutputParser()

while True:
    query = input('You can ask anything: ')
    if query.lower() == 'exit' or query.lower() == 'quit': break
    
    response = agent.invoke({'messages': query}, config)
    print('AI Response:\n', parser.invoke(response['messages'][-1]))