from langchain.agents import AgentType, Tool, initialize_agent
from langchain.chains import LLMMathChain
# from langchain.llms.openai import OpenAI
from langchain.tools import DuckDuckGoSearchResults
from langchain_openai import ChatOpenAI

# 初始化LLM
llm = ChatOpenAI(temperature=0, model="gpt-4o-mini")

# 创建数学计算工具
math_chain = LLMMathChain(llm=llm)

# 创建搜索工具
search = DuckDuckGoSearchResults()

# 定义工具列表
tools = [
    Tool(
        name="Search",
        func=search.run,
        description="当你需要搜索互联网获取信息时使用此工具。输入应该是搜索查询。"
    ),
    Tool(
        name="Calculator",
        func=math_chain.run,
        description="只接受纯数学表达式（如 2*(3+4)、1.2e3/5）。不要输入自然语言。"
    )
]

# 初始化ReAct代理
agent = initialize_agent(
    tools=tools,
    llm=llm,
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    verbose=True,
    max_iterations=5,
    handle_parsing_errors=True
)

# 使用代理解决问题
response = agent.run("日本2021年人口总数是多少？这个数值的人类读法是什么？")
print(response)

