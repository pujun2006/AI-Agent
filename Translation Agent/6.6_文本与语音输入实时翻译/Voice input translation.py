import os
import time
from datetime import datetime
from dotenv import load_dotenv
from langdetect import detect
import speech_recognition as sr

# LangChain & 通义千问核心库
from langchain_community.chat_models import ChatTongyi
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# 1. 加载环境变量 (.env)
load_dotenv()


class TranslationSystem:
    """扩展的智能翻译系统，支持语音输入、提示词级术语校准、缓存与带时间戳日志记录。"""

    def __init__(self, max_retries: int = 3):
        # 1. 术语库字典 (源语言 -> 目标语言标准译名)
        self.terminology = {
            "5G network": "5G网络",
            "beamforming": "波束成形",
            "massive MIMO": "大规模多输入多输出"
        }

        # 2. 翻译内存缓存 (Cleaned Input Text -> Translated Text)
        self.translation_cache = {}

        # 3. 初始化通义千问模型客户端，并添加自动重试能力
        base_llm = ChatTongyi(
            model=os.getenv("LLM_MODEL_ID", "qwen-max"),
            dashscope_api_key=os.getenv("LLM_API_KEY") or os.getenv("DASHSCOPE_API_KEY"),
            temperature=0.2  # 翻译任务推荐较低温度，确保输出精准稳定
        )
        self.llm = base_llm.with_retry(
            stop_after_attempt=max_retries,
            wait_exponential_jitter=True
        )

        # 4. 构建带术语约束与格式规范的 ChatPromptTemplate
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", """你是一个专业的多语言翻译专家。
在翻译时，请严格遵守以下术语对照表，确保专业词汇的准确统一：
{terminology_str}

要求：
1. 保持原文的技术准确性与行文流畅度。
2. 仅返回翻译后的最终文本，不要添加任何解释、拼音或额外说明。"""),
            ("user", "请将以下文本从 [{source_lang}] 精准翻译为 [{target_lang}]：\n\n{text}")
        ])

        # 5. 声明 LCEL 链
        self.chain = self.prompt | self.llm | StrOutputParser()

    def preprocess_input(self, text: str) -> str:
        """预处理输入，去除多余空格和换行符。"""
        cleaned_text = " ".join(text.strip().split())
        print(f"Preprocessed Input: {cleaned_text}")
        return cleaned_text

    def _get_formatted_terminology(self) -> str:
        """将术语字典格式化为 Prompt 字符串"""
        return "\n".join([f"- {k}: {v}" for k, v in self.terminology.items()])

    def translate(self, text: str, target_language: str = "zh") -> str:
        """调用通义千问 API 进行精准翻译（带缓存检查与自动重试）。"""
        # 1. 检查缓存
        if text in self.translation_cache:
            print("🚀 [Cache Hit] 命中缓存，直接返回本地翻译结果。")
            return self.translation_cache[text]

        # 2. 自动检测源语言
        try:
            source_language = detect(text)
        except Exception:
            source_language = "auto"

        # 3. 执行模型调用
        try:
            translated_text = self.chain.invoke({
                "terminology_str": self._get_formatted_terminology(),
                "source_lang": source_language,
                "target_lang": target_language,
                "text": text
            }).strip()

            # 4. 写入缓存
            self.translation_cache[text] = translated_text
            print(f"Translated Output: {translated_text}")
            return translated_text

        except Exception as e:
            print(f"❌ 翻译调用失败: {str(e)}")
            return "Translation failed. Please try again later."

    def format_output(self, text: str) -> str:
        """格式化输出，添加分隔符和结束语。"""
        formatted_text = f"*** Translation Result ***\n{text}\n\n---\nThank you for using our translation service!"
        return formatted_text

    def log_request(self, input_text: str, translated_text: str):
        """记录请求、响应与时间戳日志。"""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_entry = (
            f"[{timestamp}]\n"
            f"Input: {input_text}\n"
            f"Translation: {translated_text}\n"
            f"{'-' * 40}\n"
        )
        try:
            with open("translation_log.txt", "a", encoding="utf-8") as log_file:
                log_file.write(log_entry)
            print("📝 日志已成功保存至 translation_log.txt")
        except Exception as e:
            print(f"⚠️ 日志写入失败: {str(e)}")

    def translate_and_optimize(self, input_text: str, target_language: str = "zh") -> str:
        """整合主流程：预处理 -> 翻译（含术语校准与缓存） -> 格式化 -> 日志记录。"""
        cleaned_input = self.preprocess_input(input_text)
        translated_text = self.translate(cleaned_input, target_language)
        final_output = self.format_output(translated_text)

        # 记录日志
        self.log_request(cleaned_input, translated_text)
        return final_output

    def speech_to_text(self) -> str:
        """将麦克风语音输入转换为文本。"""
        recognizer = sr.Recognizer()
        try:
            with sr.Microphone() as source:
                print("\n🎙️ 正在调整环境噪音，请稍候...")
                recognizer.adjust_for_ambient_noise(source, duration=1)
                print("🎙️ 请开始说话（对着麦克风）...")
                audio = recognizer.listen(source, timeout=5, phrase_time_limit=10)

            print("🔄 正在识别语音...")
            # 优先以中文/英文组合识别
            text = recognizer.recognize_google(audio, language="en-US")
            print(f"Recognized Speech: {text}")
            return text
        except sr.WaitTimeoutError:
            print("⚠️ 听取超时，未检测到语音输入。")
            return ""
        except sr.UnknownValueError:
            print("⚠️ 无法识别语音内容。")
            return ""
        except sr.RequestError as e:
            print(f"⚠️ 谷歌语音识别服务请求失败: {e}")
            return ""
        except Exception as e:
            print(f"⚠️ 麦克风或设备异常: {e}")
            return ""


# ================= 程序执行入口 =================
def main():
    translator = TranslationSystem()

    print("================ 欢迎使用智能翻译系统 ================")
    print("Choose input method:")
    print("1. Text Input")
    print("2. Speech Input")
    choice = input("Enter choice (1 or 2): ").strip()

    if choice == "1":
        test_input = "5G network and beamforming technology are revolutionizing communication."
        print(f"\nRaw Input: {test_input}")
        print("=" * 50)
        result = translator.translate_and_optimize(test_input)
        print("\nFinal Output:\n", result)

        # 再次执行相同的文本输入，测试缓存命中 (Cache Hit)
        print("\n--- 测试缓存命中 (Second Run) ---")
        cached_result = translator.translate_and_optimize(test_input)

    elif choice == "2":
        speech_text = translator.speech_to_text()
        if speech_text:
            result = translator.translate_and_optimize(speech_text)
            print("\nFinal Output:\n", result)
        else:
            print("未获取到有效的语音输入，程序结束。")
    else:
        print("Invalid choice. Please enter 1 or 2.")


if __name__ == "__main__":
    main()
