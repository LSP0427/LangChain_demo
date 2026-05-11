from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.messages import SystemMessage
import requests
from pydantic import BaseModel, Field
from dataclasses import dataclass
from typing import TypedDict
from langchain.tools import tool
from dotenv import load_dotenv

load_dotenv()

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

llm = ChatGoogleGenerativeAI(model='gemini-2.5-flash', temperature=0)
system_prompt = SystemMessage(content="You are a helpful assistant to answer the question from the user.")
tools = [get_weather]

# Pydantic
class ResponseFormat(BaseModel):
    """Weather info for a city."""
    summary: str = Field("", description="The summary of the weather")
    temperature_celsius: float = Field(None, description="The celsius temperature of the city")
    humidity: float = Field(None, description="The humidity of the city")

# TypedDict
# class ResponseFormat(TypedDict):
#    """Weather info for a city."""
#    summary: str
#    temperature_celsius: float
#    humidity: float

# # dataclass
# @dataclass
# class ResponseFormat:
#    """Weather info for a city."""
#    summary: str
#    temperature_celsius: float
#    humidity: float

model = create_agent(
    model=llm,
    tools=tools,
    system_prompt=system_prompt,
    response_format=ResponseFormat
)

response = model.invoke({'messages': 'How is the weather like in New York?'})

print(response['structured_response'])