import os
from dotenv import load_dotenv
from langdetect import detect
from langchain_community.chat_models import ChatTongyi
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# 1. 加载环境变量 (.env)
load_dotenv()


class TranslationSystem:
    """智能翻译系统，支持输入预处理、Prompt 级术语精准校准与内置重试机制。"""

    def __init__(self, max_retries: int = 3):
        # 1. 术语库映射表
        self.terminology = {
            "5G network": "5G网络",
            "beamforming": "波束成形",
            "massive MIMO": "大规模多输入多输出"
        }

        # 2. 初始化通义千问模型，并配置自动重试
        base_llm = ChatTongyi(
            model=os.getenv("LLM_MODEL_ID", "qwen-max"),
            dashscope_api_key=os.getenv("LLM_API_KEY") or os.getenv("DASHSCOPE_API_KEY"),
            temperature=0.2  # 翻译任务设为 0.1 ~ 0.3，保证稳定度
        )
        self.llm = base_llm.with_retry(
            stop_after_attempt=max_retries,
            wait_exponential_jitter=True
        )

        # 3. 构造精准术语约束的 Prompt 模板
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", """你是一个专业的多语言翻译专家。
在翻译时，请严格遵守以下术语对照表，确保专业词汇的准确统一：
{terminology_str}

要求：
1. 保持原文的技术准确性与行文流畅度。
2. 仅返回翻译后的最终文本，不要添加任何解释、拼音或额外说明。"""),
            ("user", "请将以下文本从 [{source_lang}] 精准翻译为 [{target_lang}]：\n\n{text}")
        ])

        # 4. 构建 LCEL 链
        self.chain = self.prompt | self.llm | StrOutputParser()

    def preprocess_input(self, text: str) -> str:
        """预处理输入，去除多余空格和换行符。"""
        cleaned_text = " ".join(text.strip().split())
        print(f"Preprocessed Input: {cleaned_text}")
        return cleaned_text

    def _format_terminology(self) -> str:
        """格式化术语表供 Prompt 使用"""
        pass  # 使用类成员属性构建

    def translate(self, text: str, target_language: str = "zh") -> str:
        """调用通义千问 API 进行精准翻译（内置术语对齐与自动重试）。"""
        # 语言检测
        try:
            source_language = detect(text)
        except Exception:
            source_language = "auto"

        # 格式化术语表字符串
        terminology_str = "\n".join([f"- {k}: {v}" for k, v in self.terminology.items()])

        try:
            translated_text = self.chain.invoke({
                "terminology_str": terminology_str,
                "source_lang": source_language,
                "target_lang": target_language,
                "text": text
            }).strip()

            print(f"Translated Output: {translated_text}")
            return translated_text
        except Exception as e:
            print(f"❌ 翻译失败: {str(e)}")
            return "Translation failed. Please try again later."

    def format_output(self, text: str) -> str:
        """格式化输出，添加分隔符和结束语。"""
        formatted_text = f"***Translation Result***\n{text}\n\n---\nThank you for using our translation service!"
        print(f"Formatted Output:\n{formatted_text}")
        return formatted_text

    def translate_and_optimize(self, input_text: str, target_language: str = "zh") -> str:
        """整合流程：预处理、翻译（含术语校准）和格式化。"""
        cleaned_input = self.preprocess_input(input_text)
        translated_text = self.translate(cleaned_input, target_language)
        final_output = self.format_output(translated_text)
        return final_output


# ================= 主程序运行 =================
if __name__ == "__main__":
    translator = TranslationSystem()

    test_input = "5G network and beamforming technology are revolutionizing communication."
    print("Raw Input:", test_input)
    print("=" * 50)

    result = translator.translate_and_optimize(test_input)
