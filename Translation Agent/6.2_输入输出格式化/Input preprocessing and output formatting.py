import os
from dotenv import load_dotenv
from langdetect import detect
from langchain_community.chat_models import ChatTongyi
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# 1. 加载环境变量 (.env)
load_dotenv()

# 2. 初始化通义千问模型客户端
llm = ChatTongyi(
    model=os.getenv("LLM_MODEL_ID", "qwen-max"),
    dashscope_api_key=os.getenv("LLM_API_KEY") or os.getenv("DASHSCOPE_API_KEY"),
    temperature=0.3  # 翻译任务推荐设为 0.1~0.3，保证译文稳定精准
)


def preprocess_input(text: str) -> str:
    """输入预处理：去除前后空白并规范化段落间距"""
    lines = [line.strip() for line in text.strip().split("\n") if line.strip()]
    cleaned_text = " ".join(lines)
    print(f"Preprocessed Input: {cleaned_text}")
    return cleaned_text


def translate_text(input_text: str, target_language: str = "zh") -> str:
    """调用通义千问进行多语言精准翻译"""
    # 自动检测输入语言
    try:
        source_language = detect(input_text)
    except Exception:
        source_language = "auto"
    print(f"Detected Source Language: {source_language}")

    # 构建 Chat Prompt 模板
    prompt = ChatPromptTemplate.from_messages([
        ("system", """你是一个专业的多语言翻译专家。
要求：
1. 准确传达原文语义，语言表达符合目标语言的习惯。
2. 保持专业术语的准确性与上下文流畅度。
3. 仅返回翻译后的文本，不要包含任何解释、说明或标点标记。"""),
        ("user", "请将以下文本从 [{source_lang}] 翻译为 [{target_lang}]：\n\n{text}")
    ])

    # 声明 LCEL 链 (Prompt -> LLM -> String Output Parser)
    chain = prompt | llm | StrOutputParser()

    # 调用模型执行翻译
    translated_text = chain.invoke({
        "source_lang": source_language,
        "target_lang": target_language,
        "text": input_text
    })

    print(f"Translated Output: {translated_text}")
    return translated_text.strip()


def format_output(text: str) -> str:
    """输出优化：添加格式和标记"""
    formatted_text = f"*** Translation Result ***\n{text}\n\n---\nThank you for using the translation service!"
    return formatted_text


# 主程序逻辑
def main():
    input_text = """
    The rapid development of 5G networks has revolutionized wireless communication,
    enabling new services such as IoT and smart cities.
    """
    print(f"Raw Input:\n{input_text}")
    print("=" * 40)

    # 1. 输入预处理
    cleaned_text = preprocess_input(input_text)
    print("-" * 40)

    # 2. 调用通义千问翻译
    translated_text = translate_text(cleaned_text, target_language="zh")
    print("-" * 40)

    # 3. 输出优化格式
    final_output = format_output(translated_text)
    print("\nFinal Optimized Output:\n")
    print(final_output)


if __name__ == "__main__":
    main()
