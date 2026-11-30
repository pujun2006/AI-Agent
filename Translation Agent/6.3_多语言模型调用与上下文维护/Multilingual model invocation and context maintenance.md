Multilingual model invocation and context maintenance.py代码实现了一个**基于 LangChain（`ChatTongyi` + `ChatPromptTemplate` + `MessagesPlaceholder` + `StrOutputParser`）的多轮上下文消解翻译智能体（`ContextAwareTranslationAgent`）**。

核心改进在于**指代消解**：翻译时不只做字面替换，而是结合多轮对话历史，将 `it`、`this`、`these`、`they` 等代词还原为具体实体名词后输出译文。上方注释段是早期的 `TranslationAgent` 探索版本，下方激活段是强化指代消解约束后的优化版本。

---

## 一、 核心模块与执行流程

### 1. 模型初始化与滑动窗口记忆

* **`ChatTongyi`**：默认使用 `qwen-max`（可由 `LLM_MODEL_ID` 覆盖），优先读取 `LLM_API_KEY` 或 `DASHSCOPE_API_KEY`。此处将 `temperature` 降至 `0.1`，增强对严格指令的遵循度。
* **`_get_trimmed_history`**：维护 `self.conversation_history` 消息列表，每次只截取最近 `max_history_turns * 2` 条消息（一问一答计为 2 条），防止多轮对话过长导致 Token 超限。

### 2. 上下文消解提示词与 LCEL 链

* **`MessagesPlaceholder(variable_name="history")`** 在系统指令与当前用户输入之间注入历史对话，让模型能够跨轮次追踪前文提及的技术术语或实体。
* **系统与用户规则**：明确要求遇到指代词时替换为具体实体名词，不直接译作模糊的“它”“这个”“这些”，且只输出译文不附带解释。
* **`self.chain = self.prompt | self.llm | StrOutputParser()`**：按顺序执行模板渲染、大模型推理与字符串提取。

### 3. 多轮翻译与历史回写（`translate`）

1. 传入当前截断后的 `history`、`target_lang` 与 `user_message` 调用 `self.chain.invoke(...)`。
2. 将本轮原始英文输入 `HumanMessage(content=user_message)` 与带前缀的译文 `AIMessage(content=f"翻译为：{translated_text}")` 追加到 `self.conversation_history`，供后续轮次参考。

### 4. 测试场景（`main`）

* **第 1 轮**：`"What is 5G technology?"` 建立核心主题（5G 技术）。
* **第 2 轮**：`"How does beamforming work in it?"` 中的 `it` 指向前文的 5G 技术。
* **第 3 轮**：`"Explain the main advantages of these technologies."` 中的 `these technologies` 指向前文出现的相关技术。

---

## 二、 运行结果
<img width="653" height="351" alt="8eea1bee-8f72-47d2-93d4-f0c7c1faace8" src="https://github.com/user-attachments/assets/79b83e6e-e520-42ae-9a42-4cc7101508f6" />

---
## 三、 潜在问题与工程改进点

1. **硬性禁词可能破坏自然表达**
* 规则写明“绝对不要原封不动地翻译成‘它’、‘这个’、‘这些’或‘其中’”，但在中文语境下，部分句子完全替换成全称可能显得冗长或重复；若遇到指代不明确的新话题，强行猜实体也可能引入偏差，通常建议改为“优先将指代词替换为明确实体，若指代不清晰则保持自然表达”。


2. **`target_language` 参数未真正传给用户提示词**
* `translate(self, user_message: str, target_language: str = "zh")` 接收了 `target_language`，但当前 `user` 模板写死了“翻译为中文”，而不是动态使用 `{target_lang}`；若后续需要翻译为英文、日文等其他语言，需将对应占位符接入提示词。


3. **非并发下的状态隔离**
* `self.conversation_history` 存在实例属性上，适合单会话或单个 `Agent` 实例按顺序调用；若改为多用户并发服务，应按会话 ID（`session_id`）隔离历史记录。
