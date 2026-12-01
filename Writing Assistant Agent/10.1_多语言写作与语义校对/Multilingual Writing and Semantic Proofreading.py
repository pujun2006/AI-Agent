import os
from typing import Optional
from dotenv import load_dotenv
from langdetect import detect  # 用于检测输入语言
from langchain_community.chat_models import ChatTongyi
from langchain_core.messages import SystemMessage, HumanMessage

# 1. 加载环境变量 (.env)
load_dotenv()


class WritingAssistant:
    """智能写作助手，支持多语言生成与语义校准 (基于通义千问)"""

    def __init__(self, terminology: Optional[dict] = None):
        # 初始化通义千问大模型
        self.llm = ChatTongyi(
            model=os.getenv("LLM_MODEL_ID", "qwen-max"),
            dashscope_api_key=os.getenv("LLM_API_KEY"),
            temperature=0.3  # 翻译任务建议使用较低的随机度
        )

        # 初始化术语表，用于语义校准
        self.terminology = terminology or {
            "artificial intelligence": "AI",
            "machine learning": "ML",
            "Artificial intelligence": "AI",
            "Machine learning": "ML",
            "人工智能": "AI",
            "机器学习": "ML"
        }

    def detect_language(self, text: str) -> str:
        """检测输入文本的语言"""
        try:
            language = detect(text)
            print(f"[检测语言]: {language}")
            return language
        except Exception as e:
            print(f"[语言检测失败]: {e}")
            return "en"  # 默认使用英语

    def generate_text(self, prompt: str, target_language: str = "en") -> str:
        """使用通义千问模型生成/翻译文本"""
        try:
            # 构建标准的 LangChain 消息结构
            messages = [
                SystemMessage(
                    content=f"You are a professional translator. Translate the given text accurately into language code '{target_language}'. Only output the translation without explanation."),
                HumanMessage(content=prompt)
            ]

            # 调用通义千问模型
            response = self.llm.invoke(messages)
            generated_text = response.content.strip()
            print(f"[翻译生成]: {generated_text}")
            return generated_text
        except Exception as e:
            print(f"[文本生成失败]: {e}")
            return "Generation error."

    def apply_terminology(self, text: str) -> str:
        """校准生成文本中的术语（支持简单字符串替换）"""
        for term, abbreviation in self.terminology.items():
            text = text.replace(term, abbreviation)
        print(f"[术语校准]: {text}")
        return text

    def translate_and_calibrate(self, input_text: str, target_language: str) -> str:
        """综合流程：检测语言、生成文本并校准术语"""
        detected_language = self.detect_language(input_text)
        generated_text = self.generate_text(input_text, target_language)
        calibrated_text = self.apply_terminology(generated_text)
        return calibrated_text


# ==========================================
# 测试运行
# ==========================================
if __name__ == "__main__":
    # 初始化写作助手
    assistant = WritingAssistant()

    # 单条测试
    print("=== 单条测试 ===")
    input_text = "Artificial intelligence is transforming industries worldwide."
    target_language = "zh"  # 目标语言：中文
    result = assistant.translate_and_calibrate(input_text, target_language)
    print("Final Output:", result)

    print("\n" + "=" * 50 + "\n")

    # 批次测试代码：多语言生成与语义校准
    print("=== 多语言批量测试 ===")
    test_inputs = [
        ("Artificial intelligence is revolutionizing healthcare.", "zh"),
        ("机器学习正在改变金融行业。", "en"),
        ("L'intelligence artificielle transforme l'éducation.", "en"),
        ("La inteligencia artificial está cambiando el mundo.", "fr")
    ]

    for input_text, target_lang in test_inputs:
        print(f"\nInput: {input_text}")
        print(f"Target Language: {target_lang}")
        final_res = assistant.translate_and_calibrate(input_text, target_lang)
        print(f"Final Output: {final_res}")
