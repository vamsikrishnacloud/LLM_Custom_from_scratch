# Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE.txt).
# Source for "Build a Large Language Model From Scratch"
#   - https://www.manning.com/books/build-a-large-language-model-from-scratch
# Code: https://github.com/rasbt/LLMs-from-scratch

import matplotlib.pyplot as plt
import os
import torch
import tiktoken
import sys

# Import from local files
from previous_chapters import GPTModel, create_dataloader_v1, generate_text_simple


def load_text_files(folder_path):
    """Load all text files from the specified folder."""
    text_data = ""
    
    if not os.path.isdir(folder_path):
        print(f"Error: The folder '{folder_path}' does not exist.")
        return None
    
    txt_files = [f for f in os.listdir(folder_path) if f.endswith(".txt")]
    
    if not txt_files:
        print(f"Error: No text files found in '{folder_path}'.")
        return None
    
    print(f"Loading {len(txt_files)} text files from '{folder_path}'...")
    
    for filename in txt_files:
        file_path = os.path.join(folder_path, filename)
        try:
            with open(file_path, "r", encoding="utf-8") as file:
                content = file.read().strip()
                if content:  # Only add non-empty files
                    text_data += content + "\n\n"  # Add double newline between files
            print(f"✓ Loaded: {filename}")
        except Exception as e:
            print(f"✗ Error loading {filename}: {e}")
    
    if not text_data.strip():
        print("Error: All text files were empty or couldn't be read.")
        return None
    
    print(f"Successfully loaded {len(text_data)} characters from {len(txt_files)} files.")
    return text_data


def text_to_token_ids(text, tokenizer):
    encoded = tokenizer.encode(text)
    encoded_tensor = torch.tensor(encoded).unsqueeze(0)  # add batch dimension
    return encoded_tensor


def token_ids_to_text(token_ids, tokenizer):
    flat = token_ids.squeeze(0)  # remove batch dimension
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


def plot_losses(epochs_seen, tokens_seen, train_losses, val_losses):
    fig, ax1 = plt.subplots(figsize=(10, 6))

    # Plot training and validation loss against epochs
    ax1.plot(epochs_seen, train_losses, label="Training loss", color='blue')
    ax1.plot(epochs_seen, val_losses, linestyle="-.", label="Validation loss", color='red')
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel("Loss")
    ax1.legend(loc="upper right")
    ax1.grid(True, alpha=0.3)

    # Create a second x-axis for tokens seen
    ax2 = ax1.twiny()  # Create a second x-axis that shares the same y-axis
    ax2.plot(tokens_seen, train_losses, alpha=0)  # Invisible plot for aligning ticks
    ax2.set_xlabel("Tokens seen")

    plt.title("Training and Validation Loss")
    fig.tight_layout()  # Adjust layout to make room


def main(gpt_config, settings, data_folder="data", start_context="The"):
    torch.manual_seed(123)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    ##############################
    # Load data from folder
    ##############################
    text_data = load_text_files(data_folder)
    if text_data is None:
        return None, None, None, None

    ##############################
    # Initialize model
    ##############################
    print("\nInitializing model...")
    model = GPTModel(gpt_config)
    model.to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")
    
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"]
    )

    ##############################
    # Set up dataloaders
    ##############################
    print("Setting up dataloaders...")
    
    train_ratio = 0.90
    split_idx = int(train_ratio * len(text_data))

    train_loader = create_dataloader_v1(
        text_data[:split_idx],
        batch_size=settings["batch_size"],
        max_length=gpt_config["context_length"],
        stride=gpt_config["context_length"],
        drop_last=True,
        shuffle=True,
        num_workers=0
    )

    val_loader = create_dataloader_v1(
        text_data[split_idx:],
        batch_size=settings["batch_size"],
        max_length=gpt_config["context_length"],
        stride=gpt_config["context_length"],
        drop_last=False,
        shuffle=False,
        num_workers=0
    )

    print(f"Training batches: {len(train_loader)}")
    print(f"Validation batches: {len(val_loader)}")

    ##############################
    # Train model
    ##############################
    print(f"\nStarting training for {settings['num_epochs']} epochs...")
    print(f"Starting context: '{start_context}'\n")
    
    tokenizer = tiktoken.get_encoding("gpt2")

    train_losses, val_losses, tokens_seen = train_model_simple(
        model, train_loader, val_loader, optimizer, device,
        num_epochs=settings["num_epochs"], eval_freq=5, eval_iter=1,
        start_context=start_context, tokenizer=tokenizer
    )

    return train_losses, val_losses, tokens_seen, model


if __name__ == "__main__":
    
    # Model configuration - you can adjust these parameters
    GPT_CONFIG_CUSTOM = {
        "vocab_size": 50257,
        "context_length": 128,      # Reduced for faster training
        "emb_dim": 256,            # Reduced from 768
        "n_heads": 8,
        "n_layers": 4,             # Reduced from 12
        "drop_rate": 0.2,
        "qkv_bias": False
    }

    TRAINING_SETTINGS = {
        "learning_rate": 5e-4,
        "num_epochs": 20,
        "batch_size": 4,
        "weight_decay": 0.1
    }

    # Configuration
    DATA_FOLDER = "data"  
    START_CONTEXT = "The" 
    MODEL_SAVE_PATH = "model\custom_model.pth"
    LOSS_PLOT_PATH = "training_loss.pdf"

    print("="*60)
    print("CUSTOM LLM TRAINING")
    print("="*60)
    print(f"Data folder: {DATA_FOLDER}")
    print(f"Model config: {GPT_CONFIG_CUSTOM}")
    print(f"Training settings: {TRAINING_SETTINGS}")
    print(f"Start context: '{START_CONTEXT}'")
    print("="*60)

    ###########################
    # Train the model
    ###########################
    train_losses, val_losses, tokens_seen, model = main(
        GPT_CONFIG_CUSTOM, 
        TRAINING_SETTINGS, 
        data_folder=DATA_FOLDER,
        start_context=START_CONTEXT
    )

    if model is None:
        print("Training failed. Please check your data folder and try again.")
        sys.exit(1)

    ###########################
    # Save results
    ###########################
    print("\nTraining completed!")
    
    # Plot and save results
    epochs_tensor = torch.linspace(0, TRAINING_SETTINGS["num_epochs"], len(train_losses))
    plot_losses(epochs_tensor, tokens_seen, train_losses, val_losses)
    plt.savefig(LOSS_PLOT_PATH)
    print(f"Loss plot saved to: {LOSS_PLOT_PATH}")

    # Save model
    torch.save(model.state_dict(), MODEL_SAVE_PATH)
    print(f"Model saved to: {MODEL_SAVE_PATH}")
    
    # Test final generation
    print("\n" + "="*60)
    print("FINAL MODEL TEST")
    print("="*60)
    
    model.eval()
    tokenizer = tiktoken.get_encoding("gpt2")
    context_size = model.pos_emb.weight.shape[0]
    
    test_contexts = [START_CONTEXT, "Hello", "Once upon a time"]
    
    for test_context in test_contexts:
        encoded = tokenizer.encode(test_context)
        encoded_tensor = torch.tensor(encoded).unsqueeze(0)
        
        with torch.no_grad():
            generated = generate_text_simple(
                model=model,
                idx=encoded_tensor,
                max_new_tokens=50,
                context_size=context_size
            )
        
        generated_text = tokenizer.decode(generated.squeeze(0).tolist())
        print(f"Input: '{test_context}'")
        print(f"Generated: {generated_text}")
        print("-" * 60)
    
    print(f"\nTraining complete! You can load the model later with:")
    print(f"model = GPTModel(GPT_CONFIG_CUSTOM)")
    print(f"model.load_state_dict(torch.load('{MODEL_SAVE_PATH}', weights_only=True))")