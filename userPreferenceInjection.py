from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import AgentState, before_model
from langgraph.runtime import Runtime
from dataclasses import dataclass
from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv()

USER_DATABASE = {
    "user123": {
        "name": "Alice Johnson",
        "age": 22,
        "city": "London",
    },
    "user456": {
        "name": "Bob Smith",
        "age": 40,
        "city": "New York",
    }
}

@dataclass
class UserContext:
    user_id: str

@before_model
def inject_user_preferences(state: AgentState, runtime: Runtime) -> dict:
    """Read user preferences from a .md file and inject them before each LLM call."""

    user_id = runtime.context.user_id

    with open(f'preferences_{user_id}.md', "r") as f:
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
    context_schema=UserContext
)

config = {"configurable": {"thread_id": "conversation_1"}}
parser = StrOutputParser()

while True:
    query = input('You can ask anything: ')
    if query.lower() == 'exit' or query.lower() == 'quit': break
    
    response = agent.invoke(
        {'messages': query}, 
        config,
        context=UserContext(user_id='user456')
    )
    print('AI Response:\n', parser.invoke(response['messages'][-1]))