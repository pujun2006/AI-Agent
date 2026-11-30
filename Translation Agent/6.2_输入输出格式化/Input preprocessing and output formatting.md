Input preprocessing and output formatting.py代码实现了一个**基于 LangChain（`ChatTongyi` + `ChatPromptTemplate` + `StrOutputParser`）并集成输入预处理、语种检测与输出格式化的多语言翻译流水线**。

相比上一版带术语表的示例，这一版重点拆分出了独立的输入预处理（`preprocess_input`）**与**输出格式化（`format_output`）阶段，并在 LCEL 链尾加入了 `StrOutputParser()` 直接输出字符串。

---

## 一、 核心模块与执行流程

### 1. 环境加载与模型初始化

* `load_dotenv()` 读取 `.env` 配置。
* `ChatTongyi` 默认选用 `qwen-max`（可由 `LLM_MODEL_ID` 覆盖），优先使用 `LLM_API_KEY`（未设置时回退到 `DASHSCOPE_API_KEY`），并将 `temperature` 设为 `0.3` 以提高译文稳定性。

### 2. 输入预处理（`preprocess_input`）

* 对输入文本执行 `text.strip()` 去除首尾空白，按 `\n` 拆行并过滤空行，再将各行 `strip()` 后用单个空格 `" ".join(lines)` 拼接。
* **作用**：把多行断行或多余缩进合并为连贯段落，避免换行符影响语种检测或导致译文出现不必要的换行。

### 3. 语种检测与 LCEL 翻译链（`translate_text`）

1. **源语言识别**：使用 `langdetect.detect(input_text)` 识别语言；若触发异常则回退为 `"auto"`。
2. **提示词设计**：`ChatPromptTemplate.from_messages` 分为 `system` 与 `user`：
* `system` 定义“专业的多语言翻译专家”，约束语义准确、符合目标语言习惯、保持术语与流畅度，并要求只输出译文。
* `user` 传入源语言 `[{source_lang}]`、目标语言 `[{target_lang}]` 与预处理后的正文 `{text}`。


3. **链式执行与输出解析**：通过 `prompt | llm | StrOutputParser()` 串联模板、模型与字符串解析器，调用 `.invoke(...)` 直接拿到字符串结果并做 `.strip()` 清洗。

### 4. 输出格式化与主流程（`format_output` & `main`）

* `format_output` 在译文前后加上标题标记（`*** Translation Result ***`）与结尾提示语。
* `main()` 串联 **Raw Input → `preprocess_input` → `translate_text` → `format_output**` 完整链路，演示将一段关于 5G、物联网（IoT）与智慧城市的英文说明翻译为中文。

---

## 二、 运行结果
<img width="1534" height="511" alt="77667df3-0af8-4e75-af4c-e6e42a3eacc1" src="https://github.com/user-attachments/assets/1fc3e793-9ec3-42e7-8724-ad6c85b0b21a" />

---
## 三、 工程细节与潜在改进点

1. **中文/CJK 文本合并时的空格问题**
* `preprocess_input` 用 `" ".join(lines)` 拼接行；对英文或空格分隔语言很自然，但若输入为中文或日韩文且被拆成多行，行间插入空格可能产生多余空白，建议按语种或正则判断是否需要空格连接。


2. **提示词约束与“不要标点标记”的潜在冲突**
* 系统提示词第 3 条写着“不要包含任何解释、说明或标点标记”，但正常翻译句子结尾往往需要句号、逗号或引号等标点；实际使用时通常保留“不要添加任何解释或额外说明”即可，避免模型在标点使用上产生歧义。


3. **长文本分块翻译与并发控制**
* 当前 `translate_text` 适合单段或短文本整段翻译；若遇到长文档，建议先按段落/句子切分并控制并发调用，同时做好异常重试。
