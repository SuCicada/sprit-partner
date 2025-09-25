"""
运行前：
  pip install -qU langgraph langchain-core langchain-openai requests
  并设置环境变量 OPENAI_API_KEY

目标：
  - 手动控制工具调用（模型只提出工具建议，不直接执行）
  - 本地 JSONL 记忆：按时间戳存储对话，可按关键词回忆
  - 提供一个最小可运行的演示入口
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import requests
from langchain_core.messages import (AIMessage, BaseMessage, HumanMessage,
                                     SystemMessage)
# 使用 OpenAI 聊天模型
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph


# ------------------------
# 简易记忆：JSONL 存储与关键词回忆
# ------------------------
@dataclass
class MemoryRecord:
    ts: float
    role: str
    content: str


class JsonlMemoryStore:
    def __init__(self, filepath: str = "memory.jsonl") -> None:
        self.filepath = filepath

    def append(self, record: MemoryRecord) -> None:
        line = json.dumps({
            "ts": record.ts,
            "role": record.role,
            "content": record.content,
        }, ensure_ascii=False)
        with open(self.filepath, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def recall(self, query: str, limit: int = 5) -> List[MemoryRecord]:
        if not os.path.exists(self.filepath):
            return []
        keywords = [k for k in re.split(r"\s+", query.strip()) if k]
        matches: List[MemoryRecord] = []
        with open(self.filepath, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                text = str(obj.get("content", ""))
                if all(k.lower() in text.lower() for k in keywords):
                    matches.append(MemoryRecord(ts=float(obj.get("ts", 0)), role=str(obj.get("role", "")), content=text))
        # 最新在前
        matches.sort(key=lambda r: r.ts, reverse=True)
        return matches[:limit]


# ------------------------
# 工具注册与手动执行
# ------------------------
def get_weather(city: str) -> str:
    return f"It's always sunny in {city}!"


def http_get(url: str, timeout: float = 10.0) -> str:
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    return resp.text[:2000]


TOOL_REGISTRY: Dict[str, Callable[..., str]] = {
    "get_weather": get_weather,
    "http_get": http_get,
}


# ------------------------
# LangGraph 状态与节点
# ------------------------
class ConversationState(dict):
    messages: List[BaseMessage]
    tool_suggestions: List[Tuple[str, Dict[str, Any]]]
    memory: JsonlMemoryStore


def build_model():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("请设置 OPENAI_API_KEY 环境变量")
    # 你可改成更大的模型，如 gpt-4.1 或 o4-mini
    return ChatOpenAI(model="gpt-4o-mini")


SYSTEM_PROMPT = (
    "你是一个贴心的AI陪伴助手，具备记忆能力。\n"
    "- 当你认为需要工具时，请仅输出建议，不要执行。\n"
    "- 使用如下格式提出工具建议（可以多条）：\n"
    "  <tool name=工具名> {JSON参数对象} </tool>\n"
    "- 若无需工具，直接回答用户。\n"
)


def node_call_model(state: ConversationState) -> ConversationState:
    model = build_model()
    messages: List[BaseMessage] = state["messages"]
    # 在提示前加入系统提示
    inputs = [SystemMessage(content=SYSTEM_PROMPT)] + messages
    ai: AIMessage = model.invoke(inputs)  # type: ignore[arg-type]
    # 保存到消息
    messages.append(ai)
    # 写入记忆
    state["memory"].append(MemoryRecord(ts=time.time(), role="assistant", content=str(ai.content)))
    state["messages"] = messages
    return state


TOOL_RE = re.compile(r"<tool\\s+name=([a-zA-Z0-9_\-]+)>([\s\S]*?)</tool>")


def node_plan_tools(state: ConversationState) -> ConversationState:
    messages: List[BaseMessage] = state["messages"]
    last_ai = next((m for m in reversed(messages) if isinstance(m, AIMessage)), None)
    suggestions: List[Tuple[str, Dict[str, Any]]] = []
    if last_ai:
        text = str(last_ai.content)
        for name, json_block in TOOL_RE.findall(text):
            try:
                args = json.loads(json_block.strip() or "{}")
                suggestions.append((name, args))
            except Exception:
                continue
    state["tool_suggestions"] = suggestions
    return state


def node_execute_tools(state: ConversationState) -> ConversationState:
    suggestions: List[Tuple[str, Dict[str, Any]]] = state.get("tool_suggestions", [])
    if not suggestions:
        return state
    # 手动（程序）控制：顺序执行建议的工具
    tool_outputs: List[str] = []
    for tool_name, args in suggestions:
        tool = TOOL_REGISTRY.get(tool_name)
        if tool is None:
            tool_outputs.append(f"[tool-error] 未注册的工具: {tool_name}")
            continue
        try:
            result = tool(**args) if isinstance(args, dict) else tool()
            tool_outputs.append(f"[tool:{tool_name}] {result}")
        except Exception as e:
            tool_outputs.append(f"[tool:{tool_name}:error] {e}")
    # 将工具结果反馈给对话，以便模型总结
    feedback_text = "\n".join(tool_outputs)
    state["messages"].append(HumanMessage(content=f"工具执行结果:\n{feedback_text}"))
    state["memory"].append(MemoryRecord(ts=time.time(), role="system", content=f"TOOL_FEEDBACK: {feedback_text}"))
    # 清空建议，避免重复执行
    state["tool_suggestions"] = []
    return state


def node_summarize_with_tools(state: ConversationState) -> ConversationState:
    # 工具执行后再让模型做一次总结回复
    model = build_model()
    messages: List[BaseMessage] = state["messages"]
    ai: AIMessage = model.invoke([SystemMessage(content=SYSTEM_PROMPT)] + messages)  # type: ignore[arg-type]
    messages.append(ai)
    state["memory"].append(MemoryRecord(ts=time.time(), role="assistant", content=str(ai.content)))
    state["messages"] = messages
    return state


def build_graph() -> Any:
    graph = StateGraph(ConversationState)
    graph.add_node("call_model", node_call_model)
    graph.add_node("plan_tools", node_plan_tools)
    graph.add_node("execute_tools", node_execute_tools)
    graph.add_node("summarize", node_summarize_with_tools)

    graph.add_edge(START, "call_model")
    graph.add_edge("call_model", "plan_tools")
    graph.add_edge("plan_tools", "execute_tools")
    graph.add_edge("execute_tools", "summarize")
    graph.add_edge("summarize", END)
    return graph.compile()


def run_once(user_input: str, memory: JsonlMemoryStore) -> str:
    # 读取相关记忆做为上下文（简单拼接）
    recalls = memory.recall(user_input, limit=3)
    recall_text = "\n".join(f"[{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(r.ts))}] {r.role}: {r.content}" for r in recalls)

    state: ConversationState = {
        "messages": [
            HumanMessage(content=f"相关记忆（供参考）:\n{recall_text}" if recall_text else "(无相关记忆)"),
            HumanMessage(content=user_input),
        ],
        "tool_suggestions": [],
        "memory": memory,
    }
    # 写入用户消息到记忆
    memory.append(MemoryRecord(ts=time.time(), role="user", content=user_input))

    app = build_graph()
    result_state: ConversationState = app.invoke(state)
    # 提取最后一个 AI 消息
    ai_messages = [m for m in result_state["messages"] if isinstance(m, AIMessage)]
    return str(ai_messages[-1].content) if ai_messages else "(no response)"


def main() -> None:
    memory = JsonlMemoryStore("memory.jsonl")
    print("AI陪伴助手已启动。输入内容并回车（输入 /exit 退出，/recall 关键词 回忆）：")
    while True:
        try:
            text = input("你: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            break
        if not text:
            continue
        if text == "/exit":
            print("再见！")
            break
        if text.startswith("/recall"):
            query = text.replace("/recall", "", 1).strip()
            items = memory.recall(query, limit=10)
            for r in items:
                ts = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(r.ts))
                print(f"[{ts}] {r.role}: {r.content}")
            continue
        try:
            reply = run_once(text, memory)
        except Exception as e:
            reply = f"出错：{e}"
        print(f"助理: {reply}")


if __name__ == "__main__":
    main()