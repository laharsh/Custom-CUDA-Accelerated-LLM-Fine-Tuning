"""
Dataset loading utilities for fine-tuning
"""

from datasets import load_dataset, Dataset
import torch
from torch.utils.data import Dataset as TorchDataset
from tqdm import tqdm
import json


class TextDataset(TorchDataset):
    """PyTorch dataset for text data"""
    def __init__(self, data, tokenizer, max_length=512):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.examples = []
        
        print("Tokenizing dataset...")
        for item in tqdm(data):
            text = item['text']
            tokens = tokenizer.encode(text, max_length=max_length, truncation=True)
            if len(tokens) > 10:  # Skip very short examples
                self.examples.append(torch.tensor(tokens))
        
        print(f"  ✓ Loaded {len(self.examples)} examples")
    
    def __len__(self):
        return len(self.examples)
    
    def __getitem__(self, idx):
        tokens = self.examples[idx]
        return tokens[:-1], tokens[1:]


def collate_fn(batch):
    """Collate function with padding"""
    inputs, targets = zip(*batch)
    
    # Pad to same length
    max_len = max(x.size(0) for x in inputs)
    
    inputs_padded = torch.stack([
        torch.cat([x, torch.zeros(max_len - x.size(0), dtype=torch.long)])
        for x in inputs
    ])
    
    targets_padded = torch.stack([
        torch.cat([x, torch.zeros(max_len - x.size(0), dtype=torch.long)])
        for x in targets
    ])
    
    return inputs_padded, targets_padded


# ============================================================================
# Dataset Loaders
# ============================================================================

def load_wikitext_dataset(num_examples=10000):
    """WikiText-2 dataset (always works)"""
    print("Loading WikiText-2 dataset...")
    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    
    def format_wikitext(example):
        return {"text": example['text']}
    
    dataset = dataset.map(format_wikitext, remove_columns=dataset.column_names)
    dataset = dataset.filter(lambda x: len(x['text']) > 50)
    return dataset.select(range(min(num_examples, len(dataset))))


def load_code_dataset(num_examples=10000):
    """Python code dataset"""
    print("Loading Python code dataset...")
    
    try:
        dataset = load_dataset("code_search_net", "python", split="train")
        
        def format_code(example):
            return {"text": f"# Function: {example['func_name']}\n{example['whole_func_string']}"}
        
        dataset = dataset.map(format_code, remove_columns=dataset.column_names)
        return dataset.select(range(min(num_examples, len(dataset))))
        
    except Exception as e:
        print(f"  Failed to load code dataset: {e}")
        print("  Falling back to WikiText...")
        return load_wikitext_dataset(num_examples)


def load_instruction_dataset(num_examples=10000):
    """Instruction-following dataset"""
    print("Loading instruction dataset...")
    
    try:
        dataset = load_dataset("yahma/alpaca-cleaned", split="train")
        
        def format_instruction(example):
            instruction = example['instruction']
            input_text = example.get('input', '')
            output_text = example['output']
            
            if input_text:
                text = f"### Instruction:\n{instruction}\n\n### Input:\n{input_text}\n\n### Response:\n{output_text}"
            else:
                text = f"### Instruction:\n{instruction}\n\n### Response:\n{output_text}"
            
            return {"text": text}
        
        dataset = dataset.map(format_instruction, remove_columns=dataset.column_names)
        return dataset.select(range(min(num_examples, len(dataset))))
        
    except Exception as e:
        print(f"  Failed to load instruction dataset: {e}")
        print("  Falling back to WikiText...")
        return load_wikitext_dataset(num_examples)


def load_tinystories_dataset(num_examples=10000):
    """TinyStories dataset (small, fast)"""
    print("Loading TinyStories dataset...")
    dataset = load_dataset("roneneldan/TinyStories", split="train")
    
    def format_story(example):
        return {"text": example['text']}
    
    dataset = dataset.map(format_story, remove_columns=dataset.column_names)
    return dataset.select(range(min(num_examples, len(dataset))))


def load_custom_dataset(file_path):
    """Load custom dataset from JSON/CSV/TXT"""
    import pandas as pd
    
    print(f"Loading custom dataset from {file_path}...")
    
    if file_path.endswith('.json'):
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        if isinstance(data, list):
            data = [{"text": item} if isinstance(item, str) else item for item in data]
    
    elif file_path.endswith('.csv'):
        df = pd.read_csv(file_path)
        if 'text' not in df.columns:
            df['text'] = df.iloc[:, 0]
        data = df[['text']].to_dict('records')
    
    elif file_path.endswith('.txt'):
        with open(file_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        data = [{"text": line.strip()} for line in lines if len(line.strip()) > 50]
    
    else:
        raise ValueError(f"Unsupported file format: {file_path}")
    
    return Dataset.from_list(data)


def get_dataset(dataset_name, num_examples=10000, custom_path=None):
    """
    Get dataset by name
    
    Args:
        dataset_name: One of ["wikitext", "code", "instruction", "tinystories", "custom"]
        num_examples: Number of examples to load
        custom_path: Path to custom dataset file (if dataset_name="custom")
    """
    if dataset_name == "wikitext":
        return load_wikitext_dataset(num_examples)
    elif dataset_name == "code":
        return load_code_dataset(num_examples)
    elif dataset_name == "instruction":
        return load_instruction_dataset(num_examples)
    elif dataset_name == "tinystories":
        return load_tinystories_dataset(num_examples)
    elif dataset_name == "custom":
        if custom_path is None:
            raise ValueError("custom_path must be provided for custom dataset")
        return load_custom_dataset(custom_path)
    else:
        print(f"Unknown dataset '{dataset_name}', using WikiText...")
        return load_wikitext_dataset(num_examples)