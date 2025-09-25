from typing import List, TypedDict

import dotenv
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

dotenv.load_dotenv()

# ---------- 1) 定义有向图的状态 ----------
class ChatState(TypedDict):
    messages: List[AnyMessage]

# ---------- 2) 定义可被调用的工具 ----------
@tool
def weather(city: str) -> str:
    """Return a fake weather for a city."""
    return f"{city}: sunny 25°C (fake)"

@tool
def time_now() -> str:
    """Return a fake current time."""
    return "2025-09-23 16:00 JST (fake)"

TOOLS = [weather, time_now]

# ---------- 3) 定义 LLM 节点 ----------
# 绑定工具后，模型有需要时会产生 tool_calls

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0).bind_tools(TOOLS)

def chatbot_node(state: ChatState) -> ChatState:
    msgs = state["messages"]
    ai = llm.invoke(msgs)
    return {"messages": msgs + [ai]}

# ---------- 4) 条件路由函数：决定是否走 tools 分支 ----------
def route_tools(state: ChatState):
    # 取最后一条 AI 消息
    last = None
    for m in reversed(state["messages"]):
        if isinstance(m, AIMessage):
            last = m
            break
    # 如果 AI 想调用工具 => 走 "tools"；否则结束
    if last and getattr(last, "tool_calls", None):
        return "tools"
    return END

# ---------- 5) 组装图 ----------
builder = StateGraph(ChatState)
builder.add_node("chatbot", chatbot_node)
builder.add_node("tools", ToolNode(TOOLS))

# 开始 -> chatbot
builder.add_edge(START, "chatbot")
# chatbot 执行完后按条件决定下一步
builder.add_conditional_edges("chatbot", route_tools, {"tools": "tools", END: END})
# tools 调用完回到 chatbot（允许多次工具调用）
builder.add_edge("tools", "chatbot")

graph = builder.compile()

# ---------- 6) 试运行 ----------
if __name__ == "__main__":
    def run(user_text: str):
        print(f"\n=== USER: {user_text}")
        it = graph.stream({"messages": [HumanMessage(content=user_text)]}, stream_mode="values")
        final_state = None
        for step in it:
            final_state = step
        for msg in final_state["messages"]:
            role = msg.type
            print(f"{role.upper()}: {getattr(msg, 'content', '') or msg}")

    # 1) 不需要工具的普通问答（通常直接 END）
    run("给我讲个两句的笑话")

    # 2) 需要工具：明确问天气，模型会产生 tool_calls -> 触发 tools 分支
    run("weather(city='Tokyo') 帮我查一下东京天气（可以直接用工具）")

    # 3) 另一个工具
    run("现在几点了？可以用 tool")