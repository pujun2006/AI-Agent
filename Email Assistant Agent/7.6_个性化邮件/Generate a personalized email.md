Generate a personalized email.py代码实现了一个“固定结构模板 + 大模型动态生成核心段落”的个性化邮件生成脚本。它将稳定的商务礼仪格式交给 **Jinja2** 模板控制，把需要结合上下文灵活表达的邮件正文交给 **通义千问（Qwen）** 生成，并在 API 调用异常时提供降级兜底方案。

---

### 一、 核心架构与工作流程

1. **环境变量读取**：从 `.env` 加载模型名称与 DashScope API Key。
2. **LLM 客户端初始化**：通过 LangChain 的 `ChatTongyi` 连接通义千问模型（默认 `qwen-max`）。
3. **动态正文生成**：根据 `context` 拼接提示词（Prompt）调用大模型，生成 1–2 句不含称呼和落款的正文；若报错则回退到预设文本。
4. **模板渲染输出**：将生成的 `dynamic_content` 填入 `adaptive_template`，渲染出完整邮件。

---

### 二、 代码分步解析

#### 1. 环境变量与模型初始化

```python
load_dotenv()

llm = ChatTongyi(
    model=os.getenv("LLM_MODEL_ID", "qwen-max"),
    dashscope_api_key=os.getenv("LLM_API_KEY") or os.getenv("DASHSCOPE_API_KEY"),
    temperature=0.3
)

```

* **`load_dotenv()`**：自动读取项目根目录下的 `.env` 文件并注入环境变量，避免在代码中硬编码密钥。
* **`os.getenv("LLM_MODEL_ID", "qwen-max")`**：优先使用环境变量指定的模型 ID，未配置时默认使用 `qwen-max`。
* **`dashscope_api_key`**：兼容 `LLM_API_KEY` 和 `DASHSCOPE_API_KEY` 两种环境变量命名。
* **`temperature=0.3`**：采样温度较低，输出更克制、稳定，适合商务沟通场景；若希望措辞更丰富，可适当调高（如 `0.6–0.7`）。

#### 2. 自适应邮件模板定义

```python
adaptive_template = """
尊敬的 {{ recipient_name }}：

{{ greeting }}

{{ dynamic_content }}

此致，
{{ sender_name }}
""".strip()

```

* 使用 Jinja2 的 `{{ 变量名 }}` 占位符固定邮件框架：收件人称呼、开场寒暄、动态核心段落与落款。
* 末尾 `.strip()` 去掉首尾多余空行。

#### 3. 动态内容生成与异常降级

```python
def generate_dynamic_content(context: str) -> str:
    print(f"--> 调用通义千问模型生成关于【{context}】的内容...")

    prompt = (
        f"请围绕主题【{context}】，撰写 1-2 句简洁、专业且礼貌的邮件正文内容。"
        "要求直接输出正文语句，不要包含尊称、称呼或落款信息。"
    )

    try:
        response = llm.invoke([HumanMessage(content=prompt)])
        return response.content.strip()
    except Exception as e:
        print(f"[警告] 调用通义千问 API 失败: {e}")
        return f"关于{context}的相关工作正在按计划有序推进中，我们将持续为您更新进展。"

```

* **约束输出边界**：在 `prompt` 中明确限制句数（1–2 句）、语气（简洁、专业、礼貌）并禁止输出称呼/落款，防止与模板中的 `尊敬的 {{ recipient_name }}` 和 `此致，{{ sender_name }}` 重复。
* **`llm.invoke([HumanMessage(...)])`**：以 LangChain 标准消息对象传入提示词并同步获取响应，`response.content.strip()` 清理首尾空白。
* **降级兜底（Fallback）**：捕获网络超时、鉴权失败或限流等异常后不中断整个流程，返回一段通用进展说明，保证批量生成任务仍能产出可用草稿。

#### 4. 模板渲染与主程序入口

```python
def generate_email(data: dict) -> str:
    template = Template(adaptive_template)
    data["dynamic_content"] = generate_dynamic_content(data["context"])
    return template.render(data)


if __name__ == '__main__':
    email_data = {
        "recipient_name": "李先生",
        "greeting": "感谢您一直以来的支持与信任。",
        "context": "项目的最新进展",
        "sender_name": "张经理"
    }
    email_content = generate_email(email_data)
    print("\n=== 生成的个性化邮件内容 ===\n")
    print(email_content)

```

* **`if __name__ == '__main__':`**：确保该文件既可独立运行测试，也可被其他模块导入复用而不触发示例执行。

---

### 三、 运行结果
<img width="756" height="330" alt="27b84695-0394-46cf-a790-d7567a5dc715" src="https://github.com/user-attachments/assets/b7e814e5-de28-42ac-9028-f45e780c44f6" />

---
### 四、 潜在改进点

1. **避免直接原地修改传入的 `data` 字典**
`generate_email(data)` 中直接写了 `data["dynamic_content"] = ...`，会改动调用方传入的原字典。若需批量复用同一份基础数据，建议先拷贝（如 `payload = {**data, "dynamic_content": ...}`）。
2. **增强上下文信息量**
当前 `context` 仅传入 `"项目的最新进展"` 这样的短主题。若实际业务中有具体里程碑、延期原因或下一步行动项，把这些细节一并拼入 `prompt`，生成的正文会更具针对性，减少空泛套话。
3. **模板复用与校验**
若在循环中批量生成多封邮件，可将 `Template(adaptive_template)` 提到函数外提前编译，避免每次调用重复解析模板；同时可用 `data.get("context", "")` 防止缺少 `context` 键时抛出 `KeyError`。
