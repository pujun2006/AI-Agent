from jinja2 import Environment, TemplateError

# 1. 集中定义邮件模板
MEETING_INVITATION_TEMPLATE = """
尊敬的 {{ recipient_name }}：

我们诚挚地邀请您参加即将召开的会议：

  • 会议主题：{{ meeting_topic }}
  • 会议时间：{{ meeting_time }}
  • 会议地点：{{ meeting_location }}

如有任何疑问，请随时与我们联系。

此致，
{{ sender_name }}
""".strip()


class EmailGenerator:
    """邮件生成器类，用于管理模板渲染与数据填充"""

    def __init__(self, template_str: str):
        # 使用 Environment 管理模板，性能更好且方便拓展自定义过滤器
        self.env = Environment(autoescape=True)
        self.template = self.env.from_string(template_str)

    def generate(self, data: dict) -> str:
        """根据传入的数据字典渲染邮件内容"""
        try:
            return self.template.render(**data)
        except TemplateError as e:
            raise ValueError(f"邮件模板渲染失败，请检查数据字段: {e}")


def main():
    # 2. 准备业务数据
    meeting_data = {
        'recipient_name': '张先生',
        'meeting_topic': '项目进展讨论',
        'meeting_time': '2024年11月1日 下午3:00',
        'meeting_location': '北京总部 301 会议室',
        'sender_name': '王经理'
    }

    # 3. 实例化并生成邮件
    generator = EmailGenerator(MEETING_INVITATION_TEMPLATE)
    email_content = generator.generate(meeting_data)

    print(email_content)


if __name__ == '__main__':
    main()
