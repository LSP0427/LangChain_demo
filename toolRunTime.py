from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI
from dataclasses import dataclass
from langchain_core.output_parsers import StrOutputParser
from langchain.messages import SystemMessage, HumanMessage
import requests
from langchain.tools import tool, ToolRuntime  # ToolRuntime: 用於在工具執行時傳遞動態上下文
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
    # UserContext: 定義工具執行時的上下文結構，包含用戶特定信息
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
    # ToolRunTime[UserContext]: 接收 runtime 對象以訪問當前用戶的上下文
    """Get the information of the user: user_name, user_age, user_city"""
    user_id = runtime.context.user_id  # 從 runtime.context 獲取當前用戶ID
    
    if user_id in USER_DATABASE:
        user = USER_DATABASE[user_id]
        return json.dumps(user)
    else:
        return 'User not found'
            
llm = ChatGoogleGenerativeAI(model='gemini-2.5-flash', temperature=0)
system_prompt = SystemMessage(content="You are a helpful assistant to answer the question from the user.") # You can find the user's information using the tool: get_user_info.
tools = [get_weather, get_user_info]

model = create_agent(
    model=llm,
    tools=tools,
    system_prompt=system_prompt,
    context_schema=UserContext  # context_schema: 指定 agent 使用的上下文類型
)

parser = StrOutputParser()

response = model.invoke(
    {"messages": [HumanMessage(content='How is the weather of my city today')]},
    context=UserContext(user_id='user123')  # 傳遞用戶上下文，工具將使用此信息查詢用戶特定數據
)

print(parser.invoke(response['messages'][-1]))