import re
import torch
from torch.utils.data import TensorDataset, DataLoader

def get_data(filepath, sequence_length):
	"""
    Reads a text file, processes it, and returns a dataloader for training.
    """
	with open(filepath, 'r', encoding='utf-8') as f:
		text = f.read()

	text = text.lower()
	text = re.sub(r'[^a-z\s]', '', text)
	tokens = text.split()

	unique_tokens = sorted(list(set(tokens)))
	token_to_id = {token: i for i, token in enumerate(unique_tokens)}
	id_to_token = {i: token for token, i in token_to_id.items()}

	inputs = []
	labels = []

	for i in range(len(tokens) - sequence_length):
		input_seq = tokens[i:i + sequence_length]
		output_label = tokens[i + sequence_length]
        
		inputs.append([token_to_id[word] for word in input_seq])
		labels.append(token_to_id[output_label])

	inputs_tensor = torch.tensor(inputs)
	labels_tensor = torch.tensor(labels)
    
	dataset = TensorDataset(inputs_tensor, labels_tensor)
	dataloader = DataLoader(dataset, batch_size=128, shuffle=True) 
    
	print(f"Processed {len(tokens)} tokens.")
	print(f"Vocabulary size: {len(unique_tokens)}")
	print(f"Created {len(inputs)} training examples.")
    
	return dataloader, token_to_id, id_to_token