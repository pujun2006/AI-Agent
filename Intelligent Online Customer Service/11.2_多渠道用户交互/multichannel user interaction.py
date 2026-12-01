import os
import logging
from dotenv import load_dotenv
from flask import Flask, request, jsonify

# 1. 加载环境变量 (.env)
load_dotenv()

# 2. 导入 LangChain 的通义千问模块与消息类型
from langchain_community.chat_models import ChatTongyi
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

# 设置日志记录
logging.basicConfig(
    filename='multichannel_service.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

# 初始化 Flask 应用
app = Flask(__name__)
# 禁用 ASCII 转义，强制输出 Unicode/中文
app.config['JSON_AS_ASCII'] = False


class MultiChannelWritingAssistant:
    """多渠道写作智能体（基于 ChatTongyi）"""

    def __init__(self):
        # 3. 初始化通义千问大模型
        self.llm = ChatTongyi(
            model=os.getenv("LLM_MODEL_ID", "qwen-max"),
            dashscope_api_key=os.getenv("LLM_API_KEY"),
            temperature=0.7
        )

        # 使用结构化的消息格式管理对话上下文
        self.messages = [
            SystemMessage(content="你是一名专业的多渠道写作助手，擅长撰写各类商务邮件、公关文案及社交媒体内容。")
        ]

    def add_to_context(self, message_type: str, content: str):
        """将用户输入或模型响应添加到上下文并控制轮数"""
        if message_type == "user":
            msg = HumanMessage(content=content)
        elif message_type == "assistant":
            msg = AIMessage(content=content)
        else:
            return

        self.messages.append(msg)
        # 保持 system 消息的同时，限制最大历史记录为 10 条
        if len(self.messages) > 11:
            self.messages = [self.messages[0]] + self.messages[-10:]
        logging.info(f"Updated context ({message_type}): {content}")

    def generate_response(self, user_input: str) -> str:
        """生成文本响应"""
        self.add_to_context("user", user_input)
        try:
            # 调用 ChatTongyi 的 invoke 接口
            response = self.llm.invoke(self.messages)
            reply = response.content.strip()
            self.add_to_context("assistant", reply)
            return reply
        except Exception as e:
            logging.error(f"Error generating response: {e}")
            return "抱歉，处理您的请求时出现错误。"


# 初始化智能体
assistant = MultiChannelWritingAssistant()


@app.route('/webhook', methods=['POST'])
def webhook_handler():
    """处理来自第三方渠道的 Webhook 请求"""
    data = request.json or {}
    user_message = data.get('message', '')

    if not user_message:
        return jsonify({"reply": "发送内容不能为空"}), 400

    response = assistant.generate_response(user_message)
    return jsonify({"reply": response})


def terminal_interaction():
    """终端交互模拟"""
    print("智能写作助手 - 输入 'exit' 退出。")
    while True:
        user_input = input("用户: ").strip()
        if user_input.lower() in ['exit', 'quit']:
            print("再见！")
            break
        if not user_input:
            continue
        response = assistant.generate_response(user_input)
        print(f"助手: {response}\n")


if __name__ == "__main__":
    # 启动 Flask Web API 服务（运行后可接收 POST /webhook 请求）
    app.run(host='0.0.0.0', port=5000)

    # import requests
    #
    # url = "http://127.0.0.1:5000/webhook"
    # response = requests.post(url, json={"message": "帮我写一封道歉信"})
    #
    # # .json() 会自动将 Unicode 转义字符解码为正常中文
    # print("助手回复：")
    # print(response.json()["reply"])
