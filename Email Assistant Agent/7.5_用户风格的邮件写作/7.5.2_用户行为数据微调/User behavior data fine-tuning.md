User behavior data fine-tuning.py代码演示了使用 Hugging Face 的 `transformers` 和 `datasets` 库对轻量级大语言模型 **`Qwen/Qwen2.5-0.5B-Instruct`** 进行**全参数监督微调**（SFT 的极简形式）的完整流程。

---

### 一、 代码分步解析

#### 1. 加载分词器与模型

```python
model_name = "Qwen/Qwen2.5-0.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(model_name, trust_remote_code=True)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

```

* **`AutoTokenizer` 与 `AutoModelForCausalLM**`：分别加载文本分词器（将字符串转为 token ID）和因果语言模型（从左到右预测下一个 token，适合生成任务）。
* **`Qwen2.5-0.5B-Instruct`**：通义千问 2.5 系列中参数量约 5 亿的指令微调小模型，显存占用较低，适合本地验证或快速实验。
* **`trust_remote_code=True`**：允许加载模型仓库中包含的自定义代码逻辑。
* **`pad_token = eos_token`**：批处理时需将不同长度的句子补齐到相同长度。若分词器未单独定义填充符，将其设为句尾结束符（`eos_token`）是常见做法。

#### 2. 准备数据与 Tokenize

```python
user_data = [
    {"text": "感谢您的回复，我非常期待..."},
    {"text": "很高兴与您合作，希望一切顺利！"}
]
dataset = Dataset.from_dict({"text": [d["text"] for d in user_data]})

def tokenize_fn(examples):
    encoded = tokenizer(examples["text"], truncation=True, padding="max_length", max_length=128)
    encoded["labels"] = encoded["input_ids"].copy()
    return encoded

tokenized_data = dataset.map(tokenize_fn, batched=True)

```

* **`Dataset.from_dict`**：将 Python 列表转换为 Hugging Face `Dataset` 对象，便于后续并行映射和批处理。
* **`truncation=True, padding="max_length", max_length=128`**：超过 128 个 token 的序列会被截断，不足 128 的会被补齐至 128。
* **`labels = input_ids.copy()`**：因果语言模型通过预测下一个 token 计算交叉熵损失（Cross-Entropy Loss），模型内部会自动将 `input_ids` 与 `labels` 做错位对齐。

#### 3. 配置训练参数

```python
training_args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=3,
    per_device_train_batch_size=2,
    save_steps=10,
)

```

* **`output_dir`**：训练检查点（checkpoint）和日志的输出目录。
* **`num_train_epochs=3`**：整个数据集完整遍历 3 轮。
* **`per_device_train_batch_size=2`**：每张 GPU/设备每个 step 处理 2 条样本。
* **`save_steps=10`**：每训练 10 步保存一次模型权重。

#### 4. 初始化 `Trainer` 并启动训练

```python
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_data
)
trainer.train()

```

* **`Trainer`** 封装了前向传播、损失计算、反向传播、梯度更新、日志记录和 checkpoint 保存等训练循环细节。

#### 5. 保存微调后的模型与分词器

```python
model.save_pretrained("./fine_tuned_model")
tokenizer.save_pretrained("./fine_tuned_model")

```

* 将更新后的模型权重（如 `model.safetensors`）、配置文件及分词器文件保存到 `./fine_tuned_model`，后续可直接通过 `from_pretrained("./fine_tuned_model")` 加载推理。

---

### 二、 运行结果
<img width="1386" height="280" alt="8b7a6aad-1a4f-40ee-8083-d7d3735f2379" src="https://github.com/user-attachments/assets/28e96038-cb0e-414f-ab99-3207e11d6cfe" />

---
### 三、 实际使用中的注意事项与改进方向

这段代码适合**跑通流程、验证环境**，但在真实业务微调中通常需要注意以下几点：

1. **Padding Token 的 Loss 掩码（Loss Masking）**
直接把 `pad_token` 设为 `eos_token` 且不处理 `labels` 时，填充位置也会参与损失计算。更规范的做法是将 `labels` 中对应 `pad_token_id` 的位置设为 `-100`（PyTorch `CrossEntropyLoss` 默认忽略 `-100`）：
```python
labels = [
    [(token_id if token_id != tokenizer.pad_token_id else -100) for token_id in seq]
    for seq in encoded["input_ids"]
]

```


2. **数据量与过拟合风险**
示例中只有 2 条样本、训练 3 个 epoch，模型极易过拟合这两句话，导致通用对话能力下降或出现复读。实际微调通常需要几十到数万条高质量样本，并配合较小的学习率（如 `learning_rate=1e-5` 或 `2e-5`）。
3. **Instruct 模型的对话模板（Chat Template）**
`Qwen2.5-0.5B-Instruct` 是对话指令模型。如果微调目标是“一问一答”或特定角色扮演，建议使用 `tokenizer.apply_chat_template(...)` 构造包含 system / user / assistant 角色的格式化文本，而不是直接拼接纯文本。
4. **全参数微调 vs. LoRA（参数高效微调）**
当前代码更新模型的**全部参数**。虽然 `0.5B` 模型参数较少，但在参数量更大（如 `7B`、`14B`、`32B`）或显存受限时，通常会结合 `peft` 库使用 **LoRA**，只训练少量低秩适配矩阵，显著降低显存占用并减少灾难性遗忘。
5. **精度与硬件适配**
在支持 `bf16` 或 `fp16` 的 GPU 上，可在 `TrainingArguments` 中开启 `bf16=True`（Ampere 及更新架构推荐）或 `fp16=True` 以加快训练速度并降低显存开销。
