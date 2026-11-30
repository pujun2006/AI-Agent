import os
from dotenv import load_dotenv
from langchain_community.chat_models import ChatTongyi
from langchain_core.messages import HumanMessage
from jinja2 import Environment

# 1. 加载环境变量 (.env)
load_dotenv()

# 2. 初始化通义千问模型客户端
llm = ChatTongyi(
    model=os.getenv("LLM_MODEL_ID", "qwen-max"),
    dashscope_api_key=os.getenv("LLM_API_KEY") or os.getenv("DASHSCOPE_API_KEY"),
    temperature=0.5
)

# 结构化模板
STRUCTURED_TEMPLATE = """
尊敬的 {{ recipient_name }}：

{{ context_and_invitation }}

【会议安排】
  • 会议主题：{{ meeting_topic }}
  • 会议时间：{{ meeting_time }}
  • 会议地点：{{ meeting_location }}

{{ closing_remark }}

此致，
{{ sender_name }}
""".strip()


def generate_email_components(data: dict) -> dict:
    """使用大模型动态生成背景引入语和结语，而非简单的一句问候"""
    prompt = f"""你需要为一封会议邀请邮件撰写“开头引入”和“结尾致意”。
会议信息：
- 收件人：{data['recipient_name']}
- 发件人：{data['sender_name']}
- 主题：{data['meeting_topic']}

要求：
1. 开头引入：2-3句话，结合主题阐述为什么召开这个会议，并真诚地邀请对方。
2. 结尾致意：1-2句话，表达对对方参与的期待或沟通提示。
3. 请严格按照以下 JSON 格式输出，不要包含 Markdown 标记：
{{"intro": "开头内容", "closing": "结尾内容"}}"""

    try:
        response = llm.invoke([HumanMessage(content=prompt)])
        # 解析返回结果
        import json, re
        text = response.content.strip()
        # 兼容处理 markdown json 块
        json_match = re.search(r'\{.*\}', text, re.DOTALL)
        if json_match:
            result = json.loads(json_match.group())
            return result
    except Exception as e:
        print(f"生成组件失败: {e}")

    # 降级默认内容
    return {
        "intro": "为了更好地推进项目工作，我们诚挚地邀请您参加即将召开的会议。",
        "closing": "如有任何疑问，请随时与我们联系。"
    }


def main():
    data = {
        'recipient_name': '张先生',
        'meeting_topic': '项目进展讨论',
        'meeting_time': '2024年11月1日 下午3点',
        'meeting_location': '北京总部 301 会议室',
        'sender_name': '王经理'
    }

    # 大模型生成动态段落
    ai_components = generate_email_components(data)

    # 组合数据
    render_data = {
        **data,
        'context_and_invitation': ai_components.get('intro'),
        'closing_remark': ai_components.get('closing')
    }

    # Jinja2 渲染
    env = Environment(autoescape=True)
    template = env.from_string(STRUCTURED_TEMPLATE)
    print("=== 结构化 + AI动态段落邮件 ===\n")
    print(template.render(**render_data))


if __name__ == '__main__':
    main()
