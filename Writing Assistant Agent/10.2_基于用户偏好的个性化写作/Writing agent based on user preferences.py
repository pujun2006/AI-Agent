import os
from typing import Optional
from dotenv import load_dotenv
from langchain_community.chat_models import ChatTongyi
from langchain_core.messages import SystemMessage, HumanMessage

# 1. 加载环境变量 (.env)
load_dotenv()

# 2. 初始化通义千问大模型
llm = ChatTongyi(
    model=os.getenv("LLM_MODEL_ID", "qwen-max"),
    dashscope_api_key=os.getenv("LLM_API_KEY"),
    temperature=0.7
)


class CustomWritingAssistant:
    """个性化写作助手，支持语气、长度和风格定制（基于通义千问）"""

    def __init__(self, llm_instance: ChatTongyi):
        self.llm = llm_instance

        # 定义风格控制映射
        self.style_instructions = {
            "academic": "Use rigorous academic prose, clear structure, and precise terminology.",
            "creative": "Use engaging, vivid, and highly figurative language with rich expressions.",
            "neutral": "Maintain an objective, factual, and balanced writing style."
        }

        # 定义语气控制映射
        self.tone_instructions = {
            "formal": "Adopt a polite, professional, and serious tone.",
            "casual": "Adopt a relaxed, conversational, and friendly tone."
        }

        # 定义长度控制与 max_tokens 映射
        self.length_config = {
            "short": {"desc": "Keep it concise and brief, under 100 words.", "max_tokens": 200},
            "medium": {"desc": "Provide a moderately detailed response, around 200-300 words.", "max_tokens": 500},
            "detailed": {"desc": "Provide a comprehensive and in-depth analysis.", "max_tokens": 1000}
        }

    def generate_text(self, prompt: str, style: str, tone: str, length: str) -> str:
        """根据用户偏好生成个性化文本"""
        # 获取匹配规则或使用默认降级选项
        style_rule = self.style_instructions.get(style.lower(), self.style_instructions["neutral"])
        tone_rule = self.tone_instructions.get(tone.lower(), self.tone_instructions["formal"])
        len_cfg = self.length_config.get(length.lower(), self.length_config["medium"])

        # 构建系统提示词（System Message）指导写作规范
        system_prompt = (
            f"You are a professional writing assistant.\n"
            f"Writing Style: {style_rule}\n"
            f"Tone: {tone_rule}\n"
            f"Length Constraint: {len_cfg['desc']}"
        )

        user_prompt = f"Please write about the following topic:\n{prompt}"

        # 动态调整模型参数（语气越随和/创意越高，温度设置微调）
        temp = 0.8 if tone.lower() == "casual" or style.lower() == "creative" else 0.3

        print(f"\n[System Rules]: Style='{style}', Tone='{tone}', Length='{length}'")

        try:
            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt)
            ]

            # 使用 bind 参数动态设置 max_tokens 和 temperature，然后调用模型
            configured_llm = self.llm.bind(
                max_tokens=len_cfg["max_tokens"],
                temperature=temp
            )

            response = configured_llm.invoke(messages)
            generated_text = response.content.strip()
            return generated_text

        except Exception as e:
            print(f"Error generating text: {e}")
            return "Error generating text."


# ==========================================
# 主程序入口与测试
# ==========================================
if __name__ == "__main__":
    # 初始化写作助手
    assistant = CustomWritingAssistant(llm_instance=llm)

    print("=== 通义千问个性化写作助手已启动 ===")

    # 交互式单次调用（为了演示方便，这里提供了默认提示）
    user_prompt = "The impact of artificial intelligence on the job market"

    # 获取用户参数（带默认值备选）
    input_style = input("Choose a style (neutral, academic, creative) [default: neutral]: ").strip() or "neutral"
    input_tone = input("Choose a tone (formal, casual) [default: formal]: ").strip() or "formal"
    input_length = input("Choose a length (short, medium, detailed) [default: medium]: ").strip() or "medium"

    # 执行生成
    result = assistant.generate_text(user_prompt, input_style, input_tone, input_length)
    print("\nFinal Output:\n", result)
    print("\n" + "=" * 50 + "\n")

    # 自动化批量测试用例
    print("=== 批量测试不同组合范例 ===")
    test_cases = [
        ("The future of renewable energy", "academic", "formal", "detailed"),
        ("How to stay motivated", "creative", "casual", "short"),
        ("Benefits of cloud computing", "neutral", "formal", "medium"),
    ]

    for p, s, t, l in test_cases:
        print(f"\nTopic: {p}")
        print(f"Parameters -> Style: {s}, Tone: {t}, Length: {l}")
        output = assistant.generate_text(p, s, t, l)
        print(f"Final Output:\n{output}\n" + "-" * 30)
