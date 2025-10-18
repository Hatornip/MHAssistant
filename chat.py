from unsloth import FastLanguageModel
import torch
from transformers import TextStreamer

# --- CONFIGURATION ---
adapter_model_name = "Llama3-MentalHealth-Final" 
max_seq_length = 512 
dtype = None 
load_in_4bit = True 

print(f"--> Chargement de {adapter_model_name}...")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = adapter_model_name,
    max_seq_length = max_seq_length,
    dtype = dtype,
    load_in_4bit = load_in_4bit,
)
FastLanguageModel.for_inference(model)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "left" # Le padding à gauche est mieux pour la génération

print("\n" + "="*50)
print("🤖 LLAMA 3 PSY")
print("="*50 + "\n")

terminators = [
    tokenizer.eos_token_id,
    tokenizer.convert_tokens_to_ids("<|eot_id|>")
]

while True:
    user_input = input("\033[1;34mVous :\033[0m ") 
    if user_input.lower() in ["exit", "q", "quit"]: 
        break

    messages = [
        {"role": "user", "content": "Tu es un conseiller en santé mentale empathique. " + user_input},
    ]
    
    inputs = tokenizer.apply_chat_template(
        messages, 
        tokenize = True, 
        add_generation_prompt = True, 
        return_tensors = "pt",
    ).to("cuda")

    print("\033[1;32mIA :\033[0m ", end="") 
    
    text_streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    
    outputs = model.generate(
        input_ids = inputs,
        attention_mask = torch.ones_like(inputs).to("cuda"), 
        streamer = text_streamer,
        max_new_tokens = 200,
        use_cache = True,
        temperature = 0.6,
        eos_token_id = terminators, # Force l'arrêt PROPRE
        pad_token_id = tokenizer.pad_token_id,
    )
    
    print("\n" + "-"*30)
