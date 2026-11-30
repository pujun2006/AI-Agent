import os
import sys
import logging
from datetime import datetime
from typing import Optional
from dotenv import load_dotenv
from flask import Flask, request, jsonify
from langdetect import detect
import speech_recognition as sr

# LangChain & 通义千问适配器
from langchain_community.chat_models import ChatTongyi
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# 1. 加载环境变量 (.env)
load_dotenv()

# 初始化 Flask 应用
app = Flask(__name__)
# 设置 JSON 输出时不转义非 ASCII 字符（显示原生中文）
app.json.ensure_ascii = False

# 配置日志记录
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.FileHandler("translation_log.txt", encoding="utf-8"),
        logging.StreamHandler(sys.stdout)
    ]
)


class TranslationSystem:
    """生产级智能翻译系统：支持提示词级术语注入、内存缓存、语音识别与自动重试。"""

    def __init__(self, max_retries: int = 3):
        # 1. 标准术语词库 (源语言 -> 目标语言)
        self.terminology = {
            "5G network": "5G网络",
            "beamforming": "波束成形",
            "massive MIMO": "大规模多输入多输出"
        }

        # 2. 线程安全的内存缓存 (Cleaned Text -> Translated Text)
        self.translation_cache = {}

        # 3. 初始化通义千问模型，配置自动重试
        api_key = os.getenv("LLM_API_KEY") or os.getenv("DASHSCOPE_API_KEY")
        model_name = os.getenv("LLM_MODEL_ID", "qwen-max")

        base_llm = ChatTongyi(
            model=model_name,
            dashscope_api_key=api_key,
            temperature=0.2  # 翻译任务设为 0.1 ~ 0.3 保证译文流畅精准
        )

        self.llm = base_llm.with_retry(
            stop_after_attempt=max_retries,
            wait_exponential_jitter=True
        )

        # 4. 构建带术语约束的 ChatPromptTemplate
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", """你是一个专业的多语言技术翻译专家。
在翻译时，请严格遵守以下术语对照表，确保专业词汇的准确统一：
{terminology_str}

要求：
1. 准确传达原文语义，语言表达符合目标语言的行文习惯。
2. 仅返回翻译后的最终文本，不要包含任何解释、拼音或额外说明。"""),
            ("user", "请将以下文本从 [{source_lang}] 精准翻译为 [{target_lang}]：\n\n{text}")
        ])

        # 5. 声明 LCEL 链
        self.chain = self.prompt | self.llm | StrOutputParser()

    def preprocess_input(self, text: str) -> str:
        """预处理输入：规范化空格与换行符"""
        return " ".join(text.strip().split())

    def _get_formatted_terminology(self) -> str:
        """格式化术语表供 Prompt 使用"""
        return "\n".join([f"- {k}: {v}" for k, v in self.terminology.items()])

    def translate_text(self, text: str, target_language: str = "zh") -> str:
        """调用通义千问 API 进行翻译（带缓存检查与重试）"""
        cleaned_text = self.preprocess_input(text)
        if not cleaned_text:
            return ""

        # 1. 检查缓存 (Cache Hit)
        cache_key = f"{cleaned_text}_{target_language}"
        if cache_key in self.translation_cache:
            logging.info(f"🚀 [Cache Hit] 命中本地缓存: '{cleaned_text[:20]}...'")
            return self.translation_cache[cache_key]

        # 2. 自动检测源语言
        try:
            source_language = detect(cleaned_text)
        except Exception:
            source_language = "auto"

        # 3. 执行模型调用
        try:
            translated_text = self.chain.invoke({
                "terminology_str": self._get_formatted_terminology(),
                "source_lang": source_language,
                "target_lang": target_language,
                "text": cleaned_text
            }).strip()

            # 4. 写入缓存
            self.translation_cache[cache_key] = translated_text
            return translated_text

        except Exception as e:
            logging.error(f"❌ 翻译调用失败: {str(e)}")
            raise RuntimeError(f"Translation model failed: {str(e)}")

    def speech_to_text(self) -> str:
        """将语音输入转换为文本"""
        recognizer = sr.Recognizer()
        try:
            with sr.Microphone() as source:
                logging.info("🎙️️ 正在调整环境噪音，请稍候...")
                recognizer.adjust_for_ambient_noise(source, duration=1)
                logging.info("🎙️ 请开始说话...")
                audio = recognizer.listen(source, timeout=5, phrase_time_limit=10)

            logging.info("🔄 正在识别语音...")
            text = recognizer.recognize_google(audio, language="en-US")
            logging.info(f"Recognized Speech: {text}")
            return text
        except sr.WaitTimeoutError:
            logging.warning("⚠️ 听取超时，未检测到有效声音。")
            return ""
        except sr.UnknownValueError:
            logging.warning("⚠️ 无法识别语音内容。")
            return ""
        except Exception as e:
            logging.error(f"⚠️ 麦克风或识别服务错误: {e}")
            return ""

    def translate_and_optimize(self, input_text: str, target_language: str = "zh") -> str:
        """完整整合流程：预处理 -> 翻译与术语精准对齐 -> 日志记录"""
        translated_text = self.translate_text(input_text, target_language)
        logging.info(f"Input: {input_text} | Output: {translated_text}")
        return translated_text


# 全局单例翻译器对象
translator = TranslationSystem()


# ==========================================
# Flask HTTP REST API 路由映射
# ==========================================
@app.route('/translate', methods=['POST'])
def handle_translate():
    """API 端点：处理 HTTP 翻译请求"""
    data = request.get_json(force=True, silent=True)
    if not data:
        return jsonify({'error': 'Invalid JSON body'}), 400

    input_text = data.get('text', '').strip()
    target_language = data.get('target_language', 'zh')

    if not input_text:
        return jsonify({'error': 'No text provided'}), 400

    try:
        result = translator.translate_and_optimize(input_text, target_language)
        return jsonify({
            'code': 200,
            'source_text': input_text,
            'translated_text': result,
            'target_language': target_language
        }), 200
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/health', methods=['GET'])
def health_check():
    """API 端点：健康检查"""
    return jsonify({'status': 'healthy', 'model': os.getenv("LLM_MODEL_ID", "qwen-max")}), 200


# ==========================================
# 程序启动入口
# ==========================================
if __name__ == '__main__':
    # 如果指定了 RUN_MODE=server 环境变量，则直接以 API 模式启动服务
    run_mode = os.getenv("RUN_MODE", "interactive")

    if run_mode == "server":
        print("🚀 启动 Flask 翻译 API 服务在 http://0.0.0.0:5000 ...")
        app.run(host='0.0.0.0', port=5000, debug=False)
    else:
        # CLI 交互模式测试
        print("================ 欢迎使用通义千问智能翻译服务 ================")
        print("Choose input method:")
        print("1. Text Input (CLI Test)")
        print("2. Speech Input (Microphone)")
        print("3. Start Flask API Server Only")
        choice = input("Enter choice (1, 2, or 3): ").strip()

        if choice == "1":
            test_input = "The future of 5G networks and beamforming technology is promising."
            print(f"\nRaw Input: {test_input}")
            result = translator.translate_and_optimize(test_input)
            print(f"\nFinal Output:\n{result}\n")

        elif choice == "2":
            speech_text = translator.speech_to_text()
            if speech_text:
                result = translator.translate_and_optimize(speech_text)
                print(f"\nFinal Output:\n{result}\n")
            else:
                print("未获取到有效语音，流程退出。")

        elif choice == "3":
            print("🚀 启动 Flask 翻译 API 服务在 http://0.0.0.0:5000 ...")
            app.run(host='0.0.0.0', port=5000, debug=False)

        else:
            print("Invalid choice. Exiting.")
