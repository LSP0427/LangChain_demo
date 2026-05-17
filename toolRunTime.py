from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI
from dataclasses import dataclass
from langchain_core.output_parsers import StrOutputParser
from langchain.messages import SystemMessage, HumanMessage
import requests
from langchain.tools import tool, ToolRuntime
import json
from dotenv import load_dotenv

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
        "city": "New York"
    }
}

@dataclass
class UserContext:
    user_id: str
    
@tool
def get_weather(city: str):
    """Search the city's weather using API"""
    data = requests.get(f'https://wttr.in/{city}?format=j1').json()

    condition = data["current_condition"][0]

    response = {
        "FeelsLikeC":  condition["FeelsLikeC"],
        "cloudcover": condition["cloudcover"],
        "humidity": condition["humidity"],
        "pressure": condition["pressure"],
        "temp_C": condition["temp_C"],
        "uvIndex": condition["uvIndex"],
        "weatherDesc": condition["weatherDesc"][0]["value"]
    }

    return response

@tool
def get_user_info(runtime: ToolRuntime[UserContext]) -> str:
    """Get the information of the user: user_name, user_age, user_city"""
    user_id = runtime.context.user_id

    if user_id in USER_DATABASE:
        user_info = USER_DATABASE[user_id]
        return json.dumps(user_info)
    else:
        return 'User not found'
            
llm = ChatGoogleGenerativeAI(model='gemini-2.5-flash', temperature=0)
system_prompt = SystemMessage(content="You are a helpful assistant to answer the question from the user.")
tools = [get_weather, get_user_info]

agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt=system_prompt,
    context_schema=UserContext
)

parser = StrOutputParser()

response = agent.invoke(
    {"messages": [HumanMessage(content='How is the weather of my city today')]},
    context=UserContext(user_id='user123')
)

print(parser.invoke(response['messages'][-1]))

# for msg in response['messages']:
#     print(msg.pretty_print())