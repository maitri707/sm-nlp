import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments

class TweetDataset(torch.utils.data.Dataset):
    """Custom dataset class for PyTorch."""
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)

def train_model():
    """
    Fine-tunes a pre-trained multilingual model on our labeled tweet dataset.
    """
    # 1. Load your manually labeled data
    try:
        df = pd.read_csv("data/twitter_training_data_labeled.csv")
        # Ensure the 'text' column is string type and drop any empty rows
        df = df[df['text'].notna()]
        texts = df['text'].tolist()
        labels = df['is_relevant'].tolist()
    except FileNotFoundError:
        print("Error: Labeled training data not found. Please create it first.")
        return

    # 2. Split data into training and validation sets
    train_texts, val_texts, train_labels, val_labels = train_test_split(
        texts, labels, test_size=0.2, random_state=42
    )

    # 3. Load a pre-trained multilingual tokenizer and model
    # 'distilbert-base-multilingual-cased' is a good, lightweight choice
    model_name = "distilbert-base-multilingual-cased"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)

    # 4. Tokenize the text data
    train_encodings = tokenizer(train_texts, truncation=True, padding=True, max_length=128)
    val_encodings = tokenizer(val_texts, truncation=True, padding=True, max_length=128)
    
    # 5. Create PyTorch datasets
    train_dataset = TweetDataset(train_encodings, train_labels)
    val_dataset = TweetDataset(val_encodings, val_labels)

    # 6. Define training arguments
    training_args = TrainingArguments(
        output_dir='./results',          # Output directory
        num_train_epochs=3,              # Total number of training epochs
        per_device_train_batch_size=8,   # Batch size for training
        per_device_eval_batch_size=16,   # Batch size for evaluation
        warmup_steps=500,                # Number of warmup steps for learning rate scheduler
        weight_decay=0.01,               # Strength of weight decay
        logging_dir='./logs',            # Directory for storing logs
        logging_steps=10,
        evaluation_strategy="epoch",     # Evaluate at the end of each epoch
    )

    # 7. Create the Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset
    )

    # 8. Train the model
    print("Starting model training...")
    trainer.train()
    print("Training finished.")

    # 9. Save the fine-tuned model
    model_save_path = "./my_hazard_model"
    trainer.save_model(model_save_path)
    tokenizer.save_pretrained(model_save_path) # Also save the tokenizer
    print(f"Model saved to {model_save_path}")