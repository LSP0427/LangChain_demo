from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI
import requests
from langchain.tools import tool
from dotenv import load_dotenv

load_dotenv()

@tool("get_weather", description="Search the city's weather using API")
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


llm = ChatGoogleGenerativeAI(model='gemini-2.5-flash', temperature=0)
tools = [get_weather]

agent = create_agent(
    model=llm,
    tools = tools,
    system_prompt="You are a helpful assistant to answer the question from the user. Use the tools if needed."
)

response = agent.invoke({'messages': 'what is the weather in Tokyo?'})

print('Raw response:')
print(response)
print('-'*20)
print('Last message\'s content:')
print(response['messages'][-1].content)

# response = agent.invoke({'messages': 'How are you?'})
# print(response['messages'][-1])