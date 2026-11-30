from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments
from datasets import Dataset

# 1. 加载通义千问模型和分词器（选用适合微调的轻量模型 Qwen2.5-0.5B）
model_name = "Qwen/Qwen2.5-0.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(model_name, trust_remote_code=True)

# Qwen 没有默认 padding token，需要明确指定
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# 2. 准备用户数据进行训练
user_data = [
    {"text": "感谢您的回复，我非常期待..."},
    {"text": "很高兴与您合作，希望一切顺利！"}
]
dataset = Dataset.from_dict({"text": [d["text"] for d in user_data]})

# 编码数据，并为 Causal LM 自动生成 labels 字段
def tokenize_fn(examples):
    encoded = tokenizer(examples["text"], truncation=True, padding="max_length", max_length=128)
    encoded["labels"] = encoded["input_ids"].copy()
    return encoded

tokenized_data = dataset.map(tokenize_fn, batched=True)

# 3. 设置训练参数
training_args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=3,
    per_device_train_batch_size=2,
    save_steps=10,
)

# 4. 初始化 Trainer 并开始训练
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_data
)
trainer.train()

# 5. 保存微调模型与分词器
model.save_pretrained("./fine_tuned_model")
tokenizer.save_pretrained("./fine_tuned_model")
