import os
os.environ["TORCH_LOGS"] = "-dynamo"
os.environ["TORCHDYNAMO_VERBOSE"] = "0"

from unsloth import FastLanguageModel, get_chat_template
import torch
from trl import SFTTrainer
from transformers import TrainingArguments
from datasets import load_dataset
import gc

torch.cuda.empty_cache()
gc.collect()

# --- CONFIGURATION ---
max_seq_length = 512
dtype = None 
load_in_4bit = True 

model_name = "unsloth/llama-3-8b-Instruct-bnb-4bit"
new_model_name = "Llama3-MentalHealth-Final"

print("--> Chargement Llama 3...")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = model_name,
    max_seq_length = max_seq_length,
    dtype = dtype,
    load_in_4bit = load_in_4bit,
)

tokenizer = get_chat_template(
    tokenizer,
    chat_template = "llama-3",
    mapping = {"role" : "from", "content" : "value", "user" : "human", "assistant" : "gpt"},
)

model = FastLanguageModel.get_peft_model(
    model,
    r = 8,
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                      "gate_proj", "up_proj", "down_proj",],
    lora_alpha = 16,
    lora_dropout = 0, 
    bias = "none", 
    use_gradient_checkpointing = "unsloth", 
    random_state = 3407,
)

# --- DATASET ---
dataset = load_dataset("Amod/mental_health_counseling_conversations", split="train")

print(f"Taille avant filtrage : {len(dataset)}")
dataset = dataset.filter(lambda x: len(x['Context'] + x['Response']) < 400)
print(f"Taille après filtrage (Phrases courtes uniquement) : {len(dataset)}")

# On en prend 20 pour aller vite
dataset = dataset.select(range(20))

def formatting_prompts_func(examples):
    texts = []
    for context, response in zip(examples['Context'], examples['Response']):
        conversation = [
            {"from": "human", "value": "Tu es un psy. " + context},
            {"from": "gpt", "value": response}
        ]
        text = tokenizer.apply_chat_template(conversation, tokenize = False, add_generation_prompt = False)
        texts.append(text)
    return {"text": texts}

dataset = dataset.map(formatting_prompts_func, batched=True)

# --- ENTRAÎNEMENT ---
trainer = SFTTrainer(
    model = model,
    tokenizer = tokenizer,
    train_dataset = dataset,
    dataset_text_field = "text",
    max_seq_length = max_seq_length,
    dataset_num_proc = 1, 
    packing = False, 
    args = TrainingArguments(
        per_device_train_batch_size = 1,
        gradient_accumulation_steps = 4,
        warmup_steps = 2,
        max_steps = 20, 
        learning_rate = 2e-4,
        fp16 = not torch.cuda.is_bf16_supported(),
        bf16 = torch.cuda.is_bf16_supported(),
        logging_steps = 1,
        optim = "adamw_8bit",
        weight_decay = 0.01,
        lr_scheduler_type = "linear",
        seed = 3407,
        output_dir = "outputs",
        report_to = "none",
        dataloader_num_workers = 0,
        dataloader_pin_memory = False, 
    ),
)

print("--> Lancement Entraînement (Données filtrées)...")
trainer.train()

print("--> Sauvegarde...")
model.save_pretrained(new_model_name)
tokenizer.save_pretrained(new_model_name)
print("--> SUCCÈS !")
