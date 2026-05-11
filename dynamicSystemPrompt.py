from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI
from dataclasses import dataclass
from langchain_core.output_parsers import StrOutputParser
from langgraph.checkpoint.memory import InMemorySaver
from langchain.agents.middleware import dynamic_prompt, ModelRequest
from dotenv import load_dotenv

load_dotenv()

USER_DATABASE = {
    "user123": {
        "name": "Alice Johnson",
        "age": 22,
        "city": "London",
        "identity": "beginner"
    },
    "user456": {
        "name": "Bob Smith",
        "age": 40,
        "city": "New York",
        "identity": "expert"
    }
}

@dataclass
class UserContext:
    user_id: str
    name: str
    age: int
    city: str
    identity: str

@dynamic_prompt
def dynamic_prompt(request: ModelRequest) -> str:
    """return current user's personal prompt"""
    user_identity = request.runtime.context.identity
    user_name = request.runtime.context.name
    
    base_prompt = f"You are a helpful assistant to answer the question from the user. Treat user as {user_name}."
    match user_identity:
        case 'beginner':
            return f'{base_prompt} + Keep the explaination as simple as possible.'
        case 'expert':
            return f'{base_prompt} + Provide detail technical responses.'
        case _:
            return base_prompt

         
llm = ChatGoogleGenerativeAI(model='gemini-2.5-flash', temperature=0)

agent = create_agent(
    model = llm,
    middleware=[dynamic_prompt],
    context_schema=UserContext,
    checkpointer=InMemorySaver()
)

config = {"configurable": {"thread_id": "conversation_1"}}

parser = StrOutputParser()

user_id = 'user123'
user_data = USER_DATABASE.get(user_id, {})

while True:
    query = input('You can ask anything: ')
    if query.lower() == 'exit' or query.lower() == 'quit': 
        break
    
    response = agent.invoke(
        {"messages": query},
        config,
        context=UserContext(
            user_id=user_id,
            name=user_data.get('name', ''),
            age=user_data.get('age', 0),
            city=user_data.get('city', ''),
            identity=user_data.get('identity', '')
        )
    )
    
    print('AI Response:\n', parser.invoke(response['messages'][-1]))