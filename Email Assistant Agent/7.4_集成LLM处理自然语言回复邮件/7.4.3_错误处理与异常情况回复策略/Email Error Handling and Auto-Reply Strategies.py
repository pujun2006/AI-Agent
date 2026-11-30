import os
from dotenv import load_dotenv
from langchain_community.chat_models import ChatTongyi
from langchain_core.messages import SystemMessage, HumanMessage
from jinja2 import Environment, TemplateError

# 1. 加载环境变量 (.env)
load_dotenv()

# 2. 初始化通义千问模型客户端
llm = ChatTongyi(
    model=os.getenv("LLM_MODEL_ID", "qwen-max"),
    dashscope_api_key=os.getenv("LLM_API_KEY") or os.getenv("DASHSCOPE_API_KEY"),
    temperature=0.3  # 保持生成内容精准稳定
)


def generate_user_friendly_error_response(technical_error: str, user_context: str = "") -> str:
    """使用通义千问将技术错误转化为礼貌、易懂的用户提示，并给出排查建议"""
    system_prompt = """你是一位专业、耐心且有礼貌的客户服务与技术支持专家。
你的任务是将后台返回的技术错误信息转换为面向普通用户的友好提示。

要求：
1. 语气礼貌真诚，对给用户带来的不便表达歉意。
2. 用通俗易懂的语言解释可能的原因，避免直接抛出晦涩的代码报错信息（如 Key, Exception 等）。
3. 给出 1-2 条明确且可操作的建议（例如：检查填写的数据、稍后重试或联系管理员）。
4. 内容简洁，控制在 100 字以内。"""

    user_prompt = f"场景上下文：{user_context}\n系统技术报错：{technical_error}"

    try:
        response = llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt)
        ])
        return response.content.strip()
    except Exception as e:
        print(f"[警告] 调用大模型生成错误回复失败: {e}")
        # 兜底回复（Fallback）
        return "抱歉，系统当前处理您的请求时遇到了点小问题。请检查输入信息是否完整后重试，或联系技术支持人员。"


def render_meeting_email(data: dict) -> str:
    """示例业务函数：渲染会议邮件（包含数据校验与异常处理）"""
    template_str = """
尊敬的 {{ recipient_name }}：

我们诚挚地邀请您参加【{{ meeting_topic }}】。
时间：{{ meeting_time }}
地点：{{ meeting_location }}

此致，
{{ sender_name }}
""".strip()

    # 1. 业务预校验
    required_fields = ['recipient_name', 'meeting_topic', 'meeting_time', 'meeting_location', 'sender_name']
    missing_fields = [field for field in required_fields if field not in data or not data[field]]
    if missing_fields:
        raise KeyError(f"缺少必填的数据字段: {', '.join(missing_fields)}")

    # 2. 模板渲染
    env = Environment(autoescape=True)
    template = env.from_string(template_str)
    return template.render(**data)


def safe_execute_email_generation(data: dict):
    """安全执行包装函数：捕获异常并生成大模型错误回复"""
    try:
        print("--> 正在尝试生成邮件内容...")
        result = render_meeting_email(data)
        print("=== 邮件生成成功 ===\n")
        print(result)
        return result
    except Exception as e:
        technical_error = str(e)
        print(f"\n[系统内部日志] 捕获到业务异常: {technical_error}")

        # 调用大模型生成面向用户的礼貌回复
        friendly_response = generate_user_friendly_error_response(
            technical_error=technical_error,
            user_context="用户正在尝试生成一封会议邀请邮件"
        )

        print("\n=== 返回给用户的提示 ===\n")
        print(friendly_response)
        return None


# ---------------------------------------------------------------------------
# 3. 运行测试示例
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    print("--- 测试 1：数据完整，正常生成 ---")
    valid_data = {
        'recipient_name': '张先生',
        'meeting_topic': '项目进展讨论',
        'meeting_time': '2024年11月1日 下午3点',
        'meeting_location': '北京总部 301 会议室',
        'sender_name': '王经理'
    }
    safe_execute_email_generation(valid_data)

    print("\n" + "=" * 50 + "\n")

    print("--- 测试 2：缺少必填字段，触发异常捕获与 AI 错误回复 ---")
    invalid_data = {
        'recipient_name': '张先生',
        'meeting_topic': '项目进展讨论',
        # 故意漏掉 meeting_time, meeting_location, sender_name
    }
    safe_execute_email_generation(invalid_data)
