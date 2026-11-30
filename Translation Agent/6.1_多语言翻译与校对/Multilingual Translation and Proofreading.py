import os
from dotenv import load_dotenv
from langdetect import detect
from langchain_community.chat_models import ChatTongyi
from langchain_core.prompts import ChatPromptTemplate

# 1. 加载环境变量
load_dotenv()

# 2. 初始化通义千问模型
# 提示：翻译任务推荐把 temperature 调低（如 0.2 ~ 0.3），能显著减少幻觉并提高术语准确度
llm = ChatTongyi(
    model=os.getenv("LLM_MODEL_ID", "qwen-max"),
    dashscope_api_key=os.getenv("LLM_API_KEY") or os.getenv("DASHSCOPE_API_KEY"),
    temperature=0.3
)

# 3. 定义术语词库
TERMINOLOGY = {
    "massive MIMO": "大规模多输入多输出",
    "beamforming": "波束成形",
    "5G network": "5G网络"
}


def build_terms_string(terminology_dict: dict) -> str:
    """格式化术语字典为 Prompt 字符串"""
    return "\n".join([f"- {k}: {v}" for k, v in terminology_dict.items()])


def translate_text(input_text: str, target_language: str = "zh") -> str:
    """基于 ChatTongyi 的多语言翻译函数，带术语约束"""
    # 检测输入语言
    try:
        source_language = detect(input_text)
    except Exception:
        source_language = "auto"
    print(f"Detected source language: {source_language}")

    # 构建带术语约束的 ChatPromptTemplate
    terms_str = build_terms_string(TERMINOLOGY)

    prompt = ChatPromptTemplate.from_messages([
        ("system", """你是一个专业的多语言技术翻译专家。
在翻译时，请严格遵守以下术语对照表，确保专业词汇的准确统一：
{terms}

要求：
1. 保持原文的技术准确性与行文流畅度。
2. 仅返回最终翻译后的文本，不要添加任何解释或额外说明。"""),
        ("user", "请将以下文本从 [{source_lang}] 翻译为 [{target_lang}]：\n\n{text}")
    ])

    # 组合 LCEL (LangChain Expression Language) 执行链
    chain = prompt | llm

    # 调用模型
    response = chain.invoke({
        "terms": terms_str,
        "source_lang": source_language,
        "target_lang": target_language,
        "text": input_text
    })

    translated_text = response.content.strip()
    return translated_text


# ================= 测试运行 =================
if __name__ == "__main__":
    input_text = "The 5G network uses massive MIMO and beamforming technologies to improve performance."
    print("\nIutput:\n", input_text)

    translated_output = translate_text(input_text, target_language="zh")
    print("\nFinal Output:\n", translated_output)
