Travel_booking_Agent.py代码实现了一个**基于 LangChain（`ChatTongyi` + `StructuredTool` + `PydanticOutputParser` + `ConversationTokenBufferMemory`）的自研 ReAct 风格智能体（`MyAgent`）**，通过“思考 → 解析 JSON 动作 → 执行工具 → 回写 Token 记忆 → 终结总结”的循环完成查票与购票任务。

---

## 一、 核心模块与执行流程

### 1. 工具定义与结构化协议（`Action` & `StructuredTool`）

* **业务与占位工具**：定义 `search_train_ticket` 与 `purchase_train_ticket` 两个模拟函数，通过 `StructuredTool.from_function` 封装为带名称和描述的工具对象；额外挂载 `finish_placeholder`（名称为 `"FINISH"`），作为模型判断任务结束的终止动作。
* **结构化动作模型**：`Action(BaseModel)` 约束模型输出必须包含工具名称 `name` 与参数字典 `args`，配合 `PydanticOutputParser` 生成格式说明注入提示词。

### 2. 提示词与流式回调（`prompt_text`、`final_prompt`、`MyPrintHandler`）

* **`__init_prompt`**：通过 `.partial(...)` 预先填充工具文本描述（`render_text_description(self.tools)`）与中文友好的 JSON 格式说明（`__chinese_friendly`）。
* **`MyPrintHandler`**：继承 `BaseCallbackHandler`，在 `on_llm_new_token` 中实时刷屏输出模型生成的 token，在 `on_llm_end` 换行，实现流式打印效果。

### 3. 主控制循环（`MyAgent.run`、`__step`、`__exec_action`、`__update_memory`）

1. **记忆初始化**：使用 `ConversationTokenBufferMemory(llm=self.llm, max_token_limit=4000)` 按 Token 上限滑动裁剪历史上下文，避免超出窗口长度，并写入初始上下文。
2. **单步推理与清洗（`__step`）**：流式调用 `self.llm_chain.stream(...)` 收集完整响应 `response`；调用 `__clean_json_output` 剥离 Markdown 代码块（````json ... ````）或首尾花括号外的多余说明，再由 `output_parser.parse` 解析为 `Action` 对象。
3. **终止判断与工具执行**：
* 若 `action.name == "FINISH"`，跳出循环进入最终总结。
* 否则调用 `__exec_action` 匹配工具并执行 `tool.run(args)`，捕获 `ValidationError` 或其他异常并转为字符串观测结果（`Observation`）。


4. **记忆回写与最终总结**：`__update_memory` 将本轮模型输出与工具执行结果存入 `agent_memory`；循环结束后（未超 `max_thought_steps`），使用 `final_prompt` 汇总 `memory` 历史生成最终回复。

---

## 二、 运行结果
<img width="1785" height="459" alt="5e4c47af-a610-4029-9420-e90511dee36b" src="https://github.com/user-attachments/assets/180c5b37-22e1-4652-9783-c8e0f24352a8" />

---
## 三、 工程细节与潜在改进点

1. **JSON 提取正则与嵌套结构边界**
* `__clean_json_output` 中 `\{.*?\}` 在非贪婪模式下，若模型输出的 JSON 内部包含嵌套字典（如 `{"name": "查询火车票", "args": {"origin": "北京"}}`），`\{.*?\}` 会在第一个 `}` 处提前截断；好在后续 `text.find("{")` 到 `text.rfind("}")` 会重新截取最外层花括号，但若模型输出多段含 `{}` 的文本仍需谨慎。


2. **真实购票动作的风险与确认机制**
* 购票属于外部副作用操作，当前示例直接自动调用 `purchase_train_ticket`；在真实业务中，涉及下单、支付或扣款的工具通常需要前置确认或参数校验。


3. **单步解析失败容错**
* `__step` 中若某一步模型输出无法被 `output_parser.parse` 解析，当前会直接抛出异常中断整个 `run` 循环；在多步 Agent 中可考虑增加重试或将解析错误反馈给模型进行自修正。
