from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware
from dotenv import load_dotenv

load_dotenv()

llm = ChatGoogleGenerativeAI(model='gemini-2.5-flash', temperature=0)

agent = create_agent(
    model = llm,
    middleware=[
        SummarizationMiddleware(
            model=llm,
            trigger=("messages", 5),
            keep=("messages", 1)
        )
    ],
    checkpointer=InMemorySaver()
)

config = {"configurable": {"thread_id": "conversation_1"}}

parser = StrOutputParser()

while True:
    query = input('You can ask anything:\n')

    if query.lower() == 'exit' or query.lower() == 'quit': 
        break
    
    response = agent.invoke({'messages': query}, config)
    print('AI Response:\n', parser.invoke(response['messages'][-1]))
    count = len(response['messages'])
    print(f'-------------Message Count: {count}-------------')