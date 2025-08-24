import torch
import lightning as L
from data import get_data
from model import DecoderOnlyTransformer

# 1. Set Configuration
SEQUENCE_LENGTH = 10 
D_MODEL = 64 # Increased model capacity
MAX_EPOCHS = 5 # Start with fewer epochs for the large dataset

# 2. Load Data
dataloader, token_to_id, id_to_token = get_data('book.txt', sequence_length=SEQUENCE_LENGTH)
vocab_size = len(token_to_id)

# 3. Initialize Model
model = DecoderOnlyTransformer(
    num_tokens=vocab_size, 
    d_model=D_MODEL, 
    max_len=30
)

# 4. Train Model
# Disable checkpointing and logging for simplicity
trainer = L.Trainer(
    max_epochs=MAX_EPOCHS, 
    accelerator="auto", 
    enable_checkpointing=False, 
    logger=False
)
trainer.fit(model, train_dataloaders=dataloader)

# 5. Perform Prediction
prompt = 'it was a dark and stormy' # Let's try a different prompt
print(f"\n--- Predicting based on the prompt: '{prompt}' ---")

# Process the prompt
prompt_tokens = prompt.lower().split()
model_input = torch.tensor([token_to_id.get(token, 0) for token in prompt_tokens]) # Use .get for safety

# Move model and input to the CPU for prediction
model.to("cpu")
model_input = model_input.to("cpu")

generated_ids = []
max_new_tokens = 15 # Generate a longer sequence

for _ in range(max_new_tokens):
    predictions = model(model_input.unsqueeze(0)) # Add a batch dimension
    last_predictions = predictions[:, -1, :]
    next_token_id = torch.argmax(last_predictions)
    
    if next_token_id.item() == token_to_id.get("<EOS>", -1): # Check for a possible <EOS> token
        break
        
    generated_ids.append(next_token_id.item())
    
    # Append the new word to the input for the next loop iteration
    model_input = torch.cat((model_input, next_token_id.unsqueeze(0)))

print("\nFull sequence:\n")
full_sequence = prompt + " " + " ".join([id_to_token.get(token_id, '?') for token_id in generated_ids])
print(full_sequence)