import os
import requests
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_community.chat_models import ChatTongyi

load_dotenv()


class WeatherQueryInput(BaseModel):
    city: str = Field(description="城市名称，例如 Hong Kong、Beijing")


@tool(args_schema=WeatherQueryInput)
def fetch_city_weather(city: str) -> str:
    """通过 SerpApi 搜索并提取指定城市的实时天气概况。"""
    api_key = os.getenv("SERPAPI_API_KEY", "").strip()
    if not api_key:
        return "未配置 SERPAPI_API_KEY 环境变量，无法查询天气。"

    try:
        resp = requests.get(
            "https://serpapi.com/search",
            params={
                "engine": "google",
                "q": f"{city} 天气",
                "api_key": api_key,
                "hl": "zh-cn",
            },
            timeout=10,
        )
        resp.raise_for_status()
        data = resp.json()

        # 1. 优先解析 Google 天气摘要卡片 (answer_box)
        answer_box = data.get("answer_box") or {}
        if isinstance(answer_box, dict):
            temp = answer_box.get("temperature") or answer_box.get("temp")
            unit = answer_box.get("unit", "°C")
            condition = (
                answer_box.get("weather")
                or answer_box.get("condition")
                or answer_box.get("precipitation")
                or answer_box.get("snippet")
            )
            if temp or condition:
                condition_str = condition or "未知"
                temp_str = f"{temp}{unit}" if temp is not None else "N/A"
                return f"{city}当前天气：{condition_str}，气温 {temp_str}"

        # 2. 回退到第一条自然搜索结果摘要
        organic_results = data.get("organic_results") or []
        if organic_results:
            first = organic_results[0]
            title = first.get("title", "")
            snippet = first.get("snippet", "")
            return f"{city}天气参考（{title}）：{snippet}"

        return f"未找到 {city} 的天气信息。"
    except requests.RequestException as exc:
        return f"外部天气接口调用失败：{exc}"


def ask_with_api_tool(user_query: str) -> str:
    llm = ChatTongyi(
        model=os.getenv("LLM_MODEL_ID", "qwen-max"),
        dashscope_api_key=os.getenv("LLM_API_KEY"),
        temperature=0.0,
    )
    llm_with_tools = llm.bind_tools([fetch_city_weather])

    messages = [HumanMessage(content=user_query)]
    ai_msg = llm_with_tools.invoke(messages)
    messages.append(ai_msg)

    # 如果模型决定调用工具，本地执行外部 API 并将 ToolMessage 回传
    if ai_msg.tool_calls:
        tool_map = {"fetch_city_weather": fetch_city_weather}
        for call in ai_msg.tool_calls:
            selected_tool = tool_map.get(call["name"])
            if selected_tool:
                observation = selected_tool.invoke(call["args"])
                messages.append(
                    ToolMessage(
                        content=str(observation),
                        tool_call_id=call["id"],
                    )
                )
        final_msg = llm_with_tools.invoke(messages)
        return final_msg.content

    return ai_msg.content


if __name__ == "__main__":
    print(ask_with_api_tool("帮我查一下香港现在的天气怎么样？"))