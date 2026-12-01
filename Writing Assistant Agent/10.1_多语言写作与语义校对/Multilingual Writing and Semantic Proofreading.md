Multilingual Writing and Semantic Proofreading.py代码实现了一个基于 **LangChain** 框架和阿里云通义千问（Qwen）大模型的智能翻译与术语校准工具。

以下是代码的逐模块详细说明：

---

### 1. 环境准备与依赖库导入

```python
import os
from typing import Optional
from dotenv import load_dotenv
from langdetect import detect
from langchain_community.chat_models import ChatTongyi
from langchain_core.messages import SystemMessage, HumanMessage

load_dotenv()

```

* **`dotenv` (`load_dotenv()`)**：自动读取项目根目录下的 `.env` 文件，将配置（如 API 密钥）加载到环境变量中，避免将敏感密钥硬编码在代码里。
* **`langdetect` (`detect`)**：轻量级语言检测库，用于自动识别输入文本的语种（如返回 `'en'`、`'zh-cn'`、`'fr'` 等 ISO 语言代码）。
* **`ChatTongyi`**：LangChain 社区提供的通义千问模型封装接口。
* **`SystemMessage` / `HumanMessage**`：LangChain 的标准消息对象，用于区分“系统指令（人设/规则）”和“用户输入”。

---

### 2. 核心类：`WritingAssistant`

#### ① 初始化方法 (`__init__`)

```python
def __init__(self, terminology: Optional[dict] = None):
    self.llm = ChatTongyi(
        model=os.getenv("LLM_MODEL_ID", "qwen-max"),
        dashscope_api_key=os.getenv("LLM_API_KEY"),
        temperature=0.3
    )
    self.terminology = terminology or { ... }

```

* **大模型配置**：从环境变量获取模型名称（默认 `qwen-max`）和 `LLM_API_KEY`。`temperature=0.3` 设定了较低的采样温度，使模型输出更加严谨、稳定，适合翻译等确定性较高的任务。
* **术语表 (`self.terminology`)**：支持外部传入自定义字典；若未传入，则使用内置的默认映射表（将中英文的“人工智能”、“机器学习”统一规范为缩写 `AI` 和 `ML`）。

#### ② 语言检测 (`detect_language`)

```python
def detect_language(self, text: str) -> str:
    language = detect(text)
    ...

```

* 调用 `langdetect.detect()` 识别输入文本的语言。
* 加入了 `try-except` 异常捕获：当输入文本过短、全是数字或特殊符号导致检测失败时，程序不会崩溃，而是兜底返回默认语言 `"en"`。

#### ③ 文本翻译与生成 (`generate_text`)

```python
def generate_text(self, prompt: str, target_language: str = "en") -> str:
    messages = [
        SystemMessage(content=f"You are a professional translator. Translate the given text accurately into language code '{target_language}'. Only output the translation without explanation."),
        HumanMessage(content=prompt)
    ]
    response = self.llm.invoke(messages)
    ...

```

* **Prompt 工程**：通过 `SystemMessage` 明确限制模型角色为“专业翻译”，指定目标语言代码，并强制要求**仅输出译文、不附带任何解释**，便于后续程序直接处理结果。
* **同步调用**：通过 `self.llm.invoke(messages)` 发送请求并提取返回的文本内容（`.content.strip()`）。

#### ④ 术语校准 (`apply_terminology`)

```python
def apply_terminology(self, text: str) -> str:
    for term, abbreviation in self.terminology.items():
        text = text.replace(term, abbreviation)
    return text

```

* 作为后处理（Post-processing）步骤，遍历 `self.terminology` 字典，使用字符串的 `.replace()` 方法将大模型译文中的完整词汇强制替换为标准缩写，确保输出符合行业或企业术语规范。

#### ⑤ 综合工作流 (`translate_and_calibrate`)

```python
def translate_and_calibrate(self, input_text: str, target_language: str) -> str:
    detected_language = self.detect_language(input_text)
    generated_text = self.generate_text(input_text, target_language)
    calibrated_text = self.apply_terminology(generated_text)
    return calibrated_text

```

* 将上述步骤串联成完整的处理流水线：**语言检测 $\rightarrow$ 大模型翻译 $\rightarrow$ 术语替换校准 $\rightarrow$ 返回最终结果**。

---

### 3. 主程序测试入口 (`if __name__ == "__main__":`)

代码底部提供了两类验证场景：

1. **单条测试**：将英文句子翻译为中文（`zh`），并将译文中的“人工智能”校准为 `AI`。
2. **多语言批量测试**：循环处理包含**英译中、中译英、法译英、西译法**的 4 组语料，验证跨语种翻译及多语言术语替换的稳定性。

---

### 4. 运行结果
<img width="504" height="149" alt="2c10b234-5cde-40af-9bb6-4f470361edbd" src="https://github.com/user-attachments/assets/e1a8e5e3-a7e3-4b4d-a099-f8b984061841" />
<img width="766" height="584" alt="f4ce7e1d-cf6e-4577-b1e0-96dcae625f34" src="https://github.com/user-attachments/assets/ab467a07-fc4b-48d6-beb9-828a04acda4f" />
<img width="804" height="170" alt="7297183c-6796-43cf-973f-6cb1876721ff" src="https://github.com/user-attachments/assets/de04d9e9-16c5-4d9b-84dc-3897144df3ee" />



---
### 5. 潜在优化建议（供参考）

* **未使用的变量**：在 `translate_and_calibrate` 中，`detected_language` 获取后并未实际参与后续逻辑（如跳过“源语言与目标语言一致”的无效翻译，或将该信息传入 Prompt 辅助模型理解源语种）。
* **大小写与边界匹配**：`text.replace()` 属于纯字符串匹配，例如若术语表中有 `"ai": "AI"`，可能会误伤包含 `"ai"` 的普通英文单词（如 `said` $\rightarrow$ `sAId`）。在生产环境中，建议改用正则表达式（`re.sub` 配合 `\b` 单词边界和 `re.IGNORECASE` 忽略大小写）来进行更精准的替换。
* **DashScope 环境变量规范**：`ChatTongyi` 默认读取的环境变量名通常是 `DASHSCOPE_API_KEY`，当前代码显式通过 `os.getenv("LLM_API_KEY")` 传参，运行时需确保 `.env` 文件中的键名与之对应。
