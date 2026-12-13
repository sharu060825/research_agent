from dotenv import load_dotenv
from pydantic import BaseModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser 
from langchain_classic.agents import create_tool_calling_agent, AgentExecutor
from tools import search_tool, wiki_tool, save_tool


load_dotenv()


class ResearchResponse(BaseModel):
    topic:str
    summary:str
    sources:list[str]
    tools_used:list[str]


llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

parser=PydanticOutputParser(pydantic_object=ResearchResponse)

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """

            You are a research assistant that will help generate a research paper.
            Answer the user query and use necessary tools.
            Wrap the output in this format and provide no other text.
            {format_instructions}
            """,
        ),
        ("placeholder", "{chat_history}"),
        ("human", "{query}"),
        ("placeholder", "{agent_scratchpad}"),
    ]
).partial(format_instructions=parser.get_format_instructions())


tools=[search_tool , wiki_tool , save_tool]


agent = create_tool_calling_agent(
    llm=llm,
    prompt=prompt,
    tools=tools,
)
agent_executor = AgentExecutor(agent=agent, tools=[], verbose=True)
query=input("what can i help you research about ? ")
raw_response = agent_executor.invoke(
    {"query":query, "chat_history": []}
)
print(raw_response)

try:
    output = raw_response.get("output")
    text = output[0]["text"] if isinstance(output, list) else output
    structured_response = parser.parse(text)
    print(structured_response)
except Exception as e :
    print("error parsing response",e,"Raw reponse - ", raw_response)






