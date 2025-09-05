# squad_training.py
import json
import torch
import tiktoken
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
import os

# Import model components from previous_chapters (NO CHANGES NEEDED)
from previous_chapters import GPTModel, generate_text_simple

class SQuADDataset(Dataset):
    def __init__(self, squad_data, tokenizer, max_length=256):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.examples = []
        
        # Parse SQuAD data
        for article in squad_data["data"]:
            for paragraph in article["paragraphs"]:
                context = paragraph["context"]
                for qa in paragraph["qas"]:
                    if not qa["is_impossible"]:  # Only use answerable questions
                        question = qa["question"]
                        answer = qa["answers"][0]["text"] if qa["answers"] else ""
                        
                        # Format as context + question → answer
                        formatted_text = f"Context: {context}\nQuestion: {question}\nAnswer: {answer}"
                        self.examples.append(formatted_text)

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        text = self.examples[idx]
        token_ids = self.tokenizer.encode(text, allowed_special={"<|endoftext|>"})
        
        # Truncate if too long
        if len(token_ids) > self.max_length:
            token_ids = token_ids[:self.max_length]
        
        # Create input-target pairs
        input_ids = torch.tensor(token_ids[:-1], dtype=torch.long)  # Ensure long dtype
        target_ids = torch.tensor(token_ids[1:], dtype=torch.long)  # Ensure long dtype
        
        return input_ids, target_ids

def create_squad_dataloader(squad_json_path, batch_size=4, max_length=256, shuffle=True):
    # Load SQuAD data
    with open(squad_json_path, 'r', encoding='utf-8') as f:
        squad_data = json.load(f)
    
    # Initialize tokenizer
    tokenizer = tiktoken.get_encoding("gpt2")
    
    # Create dataset
    dataset = SQuADDataset(squad_data, tokenizer, max_length)
    
    # Create dataloader
    dataloader = DataLoader(
        dataset, 
        batch_size=batch_size, 
        shuffle=shuffle, 
        collate_fn=lambda batch: collate_fn(batch, tokenizer.eot_token, max_length)
    )
    
    return dataloader

def collate_fn(batch, pad_token_id, max_length):
    input_batch, target_batch = [], []
    
    for input_ids, target_ids in batch:
        # Pad sequences to max_length - FIXED: ensure long dtype
        pad_len = max_length - len(input_ids) - 1
        input_ids = torch.cat([
            input_ids, 
            torch.tensor([pad_token_id] * pad_len, dtype=torch.long)  # Ensure long dtype
        ])
        target_ids = torch.cat([
            target_ids, 
            torch.tensor([pad_token_id] * pad_len, dtype=torch.long)  # Ensure long dtype
        ])
        
        input_batch.append(input_ids)
        target_batch.append(target_ids)
    
    return torch.stack(input_batch), torch.stack(target_batch)

def text_to_token_ids(text, tokenizer):
    encoded = tokenizer.encode(text)
    encoded_tensor = torch.tensor(encoded, dtype=torch.long).unsqueeze(0)  # Ensure long dtype
    return encoded_tensor

def token_ids_to_text(token_ids, tokenizer):
    flat = token_ids.squeeze(0)
    return tokenizer.decode(flat.tolist())

def calc_loss_batch(input_batch, target_batch, model, device):
    input_batch, target_batch = input_batch.to(device), target_batch.to(device)
    logits = model(input_batch)
    loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), target_batch.flatten())
    return loss

def calc_loss_loader(data_loader, model, device, num_batches=None):
    total_loss = 0.
    if len(data_loader) == 0:
        return float("nan")
    elif num_batches is None:
        num_batches = len(data_loader)
    else:
        num_batches = min(num_batches, len(data_loader))
    
    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i < num_batches:
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            total_loss += loss.item()
        else:
            break
    
    return total_loss / num_batches

def evaluate_model(model, train_loader, val_loader, device, eval_iter):
    model.eval()
    with torch.no_grad():
        train_loss = calc_loss_loader(train_loader, model, device, num_batches=eval_iter)
        val_loss = calc_loss_loader(val_loader, model, device, num_batches=eval_iter)
    model.train()
    return train_loss, val_loss

def generate_qa_response(model, question, context, tokenizer, device, max_new_tokens=50):
    model.eval()
    
    # Format the input with context and question
    input_text = f"Context: {context}\nQuestion: {question}\nAnswer:"
    encoded = text_to_token_ids(input_text, tokenizer).to(device)
    
    # Generate response
    context_size = model.pos_emb.weight.shape[0]
    with torch.no_grad():
        token_ids = generate_text_simple(
            model=model, 
            idx=encoded,
            max_new_tokens=max_new_tokens, 
            context_size=context_size
        )
    
    # Decode and extract just the answer part
    full_text = token_ids_to_text(token_ids, tokenizer)
    answer = full_text.split("Answer:")[-1].strip()
    
    model.train()
    return answer

def train_model_simple(model, train_loader, val_loader, optimizer, device, num_epochs,
                       eval_freq, eval_iter, tokenizer):
    train_losses, val_losses, track_tokens_seen = [], [], []
    tokens_seen = 0
    global_step = -1

    for epoch in range(num_epochs):
        model.train()

        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            loss.backward()
            optimizer.step()
            tokens_seen += input_batch.numel()
            global_step += 1

            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(
                    model, train_loader, val_loader, device, eval_iter)
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                track_tokens_seen.append(tokens_seen)
                print(f"Ep {epoch+1} (Step {global_step:06d}): "
                      f"Train loss {train_loss:.3f}, Val loss {val_loss:.3f}")

        # Test with a sample question after each epoch
        print(f"\n--- Epoch {epoch+1} QA Test ---")
        test_context = "Beyoncé Giselle Knowles-Carter is an American singer, songwriter, record producer and actress."
        test_question = "What is Beyoncé's profession?"
        answer = generate_qa_response(model, test_question, test_context, tokenizer, device)
        print(f"Q: {test_question}")
        print(f"A: {answer}\n")

    return train_losses, val_losses, track_tokens_seen

def main():
    # Configuration - Optimized for SQuAD training
    GPT_CONFIG_124M = {
        "vocab_size": 50257,
        "context_length": 256,    # Reduced for Q&A tasks
        "emb_dim": 512,           # Reduced for faster training
        "n_heads": 8,             # Reduced from original
        "n_layers": 6,            # Reduced from original
        "drop_rate": 0.1,
        "qkv_bias": False
    }

    TRAINING_SETTINGS = {
        "learning_rate": 5e-4,
        "num_epochs": 10,         # Optimal for SQuAD dataset
        "batch_size": 4,
        "weight_decay": 0.1
    }

    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load SQuAD dataset
    squad_path = "squad/train-v2.0.json"  
    train_loader = create_squad_dataloader(
        squad_path, 
        batch_size=TRAINING_SETTINGS["batch_size"],
        max_length=GPT_CONFIG_124M["context_length"]
    )
    
    # For validation, use the dev set (create another loader with dev-v2.0.json)
    val_loader = create_squad_dataloader(
        squad_path,  # In practice, use "squad/dev-v2.0.json" for validation
        batch_size=TRAINING_SETTINGS["batch_size"],
        max_length=GPT_CONFIG_124M["context_length"],
        shuffle=False
    )

    # Initialize model (from previous_chapters - NO CHANGES)
    model = GPTModel(GPT_CONFIG_124M)
    model.to(device)
    
    # Initialize optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(), 
        lr=TRAINING_SETTINGS["learning_rate"], 
        weight_decay=TRAINING_SETTINGS["weight_decay"]
    )

    # Initialize tokenizer
    tokenizer = tiktoken.get_encoding("gpt2")

    # Train model
    train_losses, val_losses, tokens_seen = train_model_simple(
        model, train_loader, val_loader, optimizer, device,
        num_epochs=TRAINING_SETTINGS["num_epochs"], 
        eval_freq=100, 
        eval_iter=5,
        tokenizer=tokenizer
    )

    # Save model
    torch.save(model.state_dict(), "model\squad_qa_model.pth")
    print("Model saved as squad_qa_model.pth")

    # Test the trained model
    print("\n=== Testing Trained Model ===")
    test_context = "Beyoncé Giselle Knowles-Carter is an American singer, songwriter, record producer and actress."
    test_questions = [
        "What is Beyoncé's profession?",
        "What is Beyoncé's full name?",
        "What kind of artist is Beyoncé?"
    ]
    
    for question in test_questions:
        answer = generate_qa_response(model, question, test_context, tokenizer, device)
        print(f"Q: {question}")
        print(f"A: {answer}\n")

if __name__ == "__main__":
    main()