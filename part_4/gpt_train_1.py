# squad_training.py (FIXED VERSION)
import json
import torch
import tiktoken
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
import os

# Import model components from previous_chapters
from previous_chapters import GPTModel, generate_text_simple


def train_model_simple(model, train_loader, val_loader, optimizer, device, num_epochs,
                       eval_freq, eval_iter, start_context, tokenizer):
    # Initialize lists to track losses and tokens seen
    train_losses, val_losses, track_tokens_seen = [], [], []
    tokens_seen = 0
    global_step = -1

    # Main training loop
    for epoch in range(num_epochs):
        model.train()  # Set model to training mode

        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()  # Reset loss gradients from previous batch iteration
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            loss.backward()  # Calculate loss gradients
            optimizer.step()  # Update model weights using loss gradients
            tokens_seen += input_batch.numel()
            global_step += 1

            # Optional evaluation step
            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(
                    model, train_loader, val_loader, device, eval_iter)
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                track_tokens_seen.append(tokens_seen)
                print(f"Ep {epoch+1} (Step {global_step:06d}): "
                      f"Train loss {train_loss:.3f}, Val loss {val_loss:.3f}")

        # Print a sample text after each epoch
        print(f"\n--- Sample generation after epoch {epoch+1} ---")
        generate_and_print_sample(model, tokenizer, device, start_context)
        print()

    return train_losses, val_losses, track_tokens_seen

class SQuADDataset(Dataset):
    def __init__(self, squad_data, tokenizer, max_length=256):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.examples = []
        
        # Parse SQuAD data - FIXED: Separate input from target
        for article in squad_data["data"]:
            for paragraph in article["paragraphs"]:
                context = paragraph["context"]
                for qa in paragraph["qas"]:
                    if not qa["is_impossible"] and qa["answers"]:
                        question = qa["question"]
                        answer = qa["answers"][0]["text"]
                        
                        # FIXED: Input = context + question, Target = answer
                        input_text = f"Context: {context}\nQuestion: {question}\nAnswer:"
                        target_text = answer
                        
                        self.examples.append((input_text, target_text))

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        input_text, target_text = self.examples[idx]
        
        # Tokenize input (context + question)
        input_ids = self.tokenizer.encode(input_text, allowed_special={"<|endoftext|>"})
        
        # Tokenize target (answer only)
        target_ids = self.tokenizer.encode(target_text, allowed_special={"<|endoftext|>"})
        
        # Ensure we don't exceed max length
        total_length = len(input_ids) + len(target_ids)
        if total_length > self.max_length:
            # Truncate target if needed
            excess = total_length - self.max_length
            target_ids = target_ids[:-excess] if excess <= len(target_ids) else []
        
        # Combine input + target for training
        combined_ids = input_ids + target_ids
        
        # Create input-target pairs (shifted by one)
        input_tensor = torch.tensor(combined_ids[:-1], dtype=torch.long)
        target_tensor = torch.tensor(combined_ids[1:], dtype=torch.long)
        
        return input_tensor, target_tensor
    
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

def generate_and_print_sample(model, tokenizer, device, start_context):
    model.eval()
    context_size = model.pos_emb.weight.shape[0]
    encoded = text_to_token_ids(start_context, tokenizer).to(device)
    with torch.no_grad():
        token_ids = generate_text_simple(
            model=model, idx=encoded,
            max_new_tokens=50, context_size=context_size
        )
        decoded_text = token_ids_to_text(token_ids, tokenizer)
        print(f"Generated text: {decoded_text.replace(chr(10), ' ')}")  # Replace newlines with spaces
    model.train()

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
        # Pad sequences to max_length
        pad_len = max_length - len(input_ids)
        input_ids = torch.cat([
            input_ids, 
            torch.tensor([pad_token_id] * pad_len, dtype=torch.long)
        ])
        target_ids = torch.cat([
            target_ids, 
            torch.tensor([pad_token_id] * pad_len, dtype=torch.long)
        ])
        
        input_batch.append(input_ids)
        target_batch.append(target_ids)
    
    return torch.stack(input_batch), torch.stack(target_batch)

def generate_qa_response(model, question, context, tokenizer, device, max_new_tokens=50):
    model.eval()
    
    # Format the input with context and question (NO answer included!)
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

# ... (rest of the functions remain the same as previous fix)

def main():
    # Configuration
    GPT_CONFIG_124M = {
        "vocab_size": 50257,
        "context_length": 256,
        "emb_dim": 512,
        "n_heads": 8,
        "n_layers": 6,
        "drop_rate": 0.1,
        "qkv_bias": False
    }

    TRAINING_SETTINGS = {
        "learning_rate": 5e-4,
        "num_epochs": 10,
        "batch_size": 4,
        "weight_decay": 0.1
    }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load SQuAD dataset
    squad_path = "squad/train-v2.0.json"
    train_loader = create_squad_dataloader(squad_path, batch_size=4, max_length=256)
    
    # Initialize model and optimizer
    model = GPTModel(GPT_CONFIG_124M).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4)
    
    tokenizer = tiktoken.get_encoding("gpt2")
    
    # Train
    train_losses, val_losses, tokens_seen = train_model_simple(
        model, train_loader, train_loader, optimizer, device,  # Using same for val for demo
        num_epochs=10, eval_freq=100, eval_iter=5, tokenizer=tokenizer
    )
    
    # Test
    test_context = "Beyoncé is a singer and actress from Houston, Texas."
    test_question = "What is Beyoncé's profession?"
    
    answer = generate_qa_response(model, test_question, test_context, tokenizer, device)
    print(f"Q: {test_question}")
    print(f"A: {answer}")

if __name__ == "__main__":
    main()