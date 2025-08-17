#%%
import json 
import matplotlib.pyplot as plt
import numpy as np
import torch
import re
from datasets import Dataset, DatasetDict 
from seqeval.metrics import classification_report, accuracy_score

from transformers import AutoModelForTokenClassification, AutoTokenizer
from transformers.data.data_collator import DataCollatorForTokenClassification
from transformers.trainer import Trainer
from transformers.training_args import TrainingArguments
#%%
MODEL_CHECKPOINT = "distilbert-base-uncased"
OUTPUT_DIR = "CV_ENTITY_EXTRACTION_MODEL"
TRAIN_FILE = "train_crawl.txt"  
EVAL_FILE = "eval_crawl.txt"    
LABEL_LIST = [
    "O",
    "B-NAME", "I-NAME",
    "B-EMAIL", "I-EMAIL",
    "B-PHONE", "I-PHONE",
    "B-TITLE", "I-TITLE"
]
LABEL_TO_ID = {label: i for i, label in enumerate(LABEL_LIST)}
ID_TO_LABEL = {i: label for i, label in enumerate(LABEL_LIST)}

#%%
# Load and Parse Data
def load_and_parse_conll_data(file_path):
    sentences = []
    current_tokens = []
    current_labels = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line == "":
                if current_tokens:
                    sentences.append(
                        {"tokens": current_tokens, "ner_tags": current_labels}
                    )
                    current_tokens = []
                    current_labels = []
            else:
                parts = line.split()
                if len(parts) == 2:
                    current_tokens.append(parts[0])
                    current_labels.append(parts[1])
                elif len(parts) == 1:
                    current_tokens.append(parts[0])
                    current_labels.append("O")
    if current_tokens:
        sentences.append(
            {"tokens": current_tokens, "ner_tags": current_labels}
        )
    return sentences

#%%
# Create Hugging Face Datasets
try:
    train_data = load_and_parse_conll_data(TRAIN_FILE)
    eval_data = load_and_parse_conll_data(EVAL_FILE)

    raw_datasets = DatasetDict(
        {
            "train": Dataset.from_list(train_data),
            "eval": Dataset.from_list(eval_data),
        }
    )
    print("CV Datasets loaded successfully:")
    print(raw_datasets)
    print("First training example:", raw_datasets["train"][0])
except FileNotFoundError:
    print(f"Error: Ensure '{TRAIN_FILE}' and '{EVAL_FILE}' exist in the current directory.")

#%%
# Tokenizer and Model
tokenizer = AutoTokenizer.from_pretrained(MODEL_CHECKPOINT)
model = AutoModelForTokenClassification.from_pretrained(
    MODEL_CHECKPOINT, num_labels=len(LABEL_LIST), id2label=ID_TO_LABEL, label2id=LABEL_TO_ID
)

#%%
# Tokenize and Align Labels
def tokenize_and_align_labels(examples):
    tokenized_inputs = tokenizer(
        examples["tokens"],
        truncation=True,
        is_split_into_words=True,
        max_length=512,
    )
    labels = []
    for i, label_sequence in enumerate(examples["ner_tags"]):
        word_ids = tokenized_inputs.word_ids(batch_index=i)
        previous_word_idx = None
        label_ids = []
        for word_idx in word_ids:
            if word_idx is None:
                label_ids.append(-100)
            elif word_idx != previous_word_idx:
                try:
                    label_ids.append(LABEL_TO_ID[label_sequence[word_idx]])
                except (KeyError, IndexError):
                    # If the label from the file is invalid or index out of range, default to 'O'
                    label_ids.append(LABEL_TO_ID["O"])
            else:
                # Handle continuation tokens (subword tokens)
                if previous_word_idx is not None and previous_word_idx < len(label_sequence):
                    original_label = label_sequence[previous_word_idx]
                    try:
                        if original_label.startswith("B-"):
                            # Convert B- tag to I- tag for continuation
                            continuation_label = "I-" + original_label[2:]
                            if continuation_label in LABEL_TO_ID:
                                label_ids.append(LABEL_TO_ID[continuation_label])
                            else:
                                label_ids.append(LABEL_TO_ID["O"])
                        elif original_label.startswith("I-"):
                            # Keep I- tag for continuation
                            if original_label in LABEL_TO_ID:
                                label_ids.append(LABEL_TO_ID[original_label])
                            else:
                                label_ids.append(LABEL_TO_ID["O"])
                        else:
                            # For O or any other tag, use O for continuation
                            label_ids.append(LABEL_TO_ID["O"])
                    except (KeyError, AttributeError):
                        # If any error occurs, default to 'O'
                        label_ids.append(LABEL_TO_ID["O"])
                else:
                    # If we can't determine the previous label, default to 'O'
                    label_ids.append(LABEL_TO_ID["O"])
            previous_word_idx = word_idx
        labels.append(label_ids)
    tokenized_inputs["labels"] = labels
    return tokenized_inputs
#%%
tokenized_datasets = raw_datasets.map(
    tokenize_and_align_labels, batched=True
)
print("\nFirst tokenized training example input_ids:", tokenized_datasets["train"][0]['input_ids'])
print("First tokenized training example labels:", tokenized_datasets["train"][0]['labels'])

#%%
# Compute Metrics - CV focused
def compute_metrics(p):
    predictions, labels = p
    predictions = np.argmax(predictions, axis=2)

    true_predictions = [
        [LABEL_LIST[p_] for (p_, l_) in zip(pred, lab) if l_ != -100]
        for pred, lab in zip(predictions, labels)
    ]
    true_labels = [
        [LABEL_LIST[l_] for (p_, l_) in zip(pred, lab) if l_ != -100]
        for pred, lab in zip(predictions, labels)
    ]

    report_dict = classification_report(
        true_labels, true_predictions, output_dict=True, zero_division=0
    )
    
    # General metrics
    results = {
        "precision": report_dict["weighted avg"]["precision"],
        "recall": report_dict["weighted avg"]["recall"],
        "f1": report_dict["weighted avg"]["f1-score"],
        "accuracy": accuracy_score(true_labels, true_predictions)
    }
    
    # Add metrics for each CV entity type
    cv_entities = ["NAME", "EMAIL", "PHONE", "SKILL", "EXPERIENCE", "EDUCATION", "TITLE"]
    for entity in cv_entities:
        if entity in report_dict:
            results[f"{entity}_f1"] = report_dict[entity]["f1-score"]
            results[f"{entity}_precision"] = report_dict[entity]["precision"]
            results[f"{entity}_recall"] = report_dict[entity]["recall"]
            
    return results

#%%
# Training Arguments
args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    learning_rate=2e-5,  
    per_device_train_batch_size=16, 
    per_device_eval_batch_size=16,
    num_train_epochs=20,  
    weight_decay=0.01,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1", 
    greater_is_better=True,
    save_total_limit=3,
    logging_strategy="epoch",
    warmup_steps=500,  
)

#%%
# Data Collator
data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer)

#%%
# Trainer
trainer = Trainer(
    model=model,
    args=args,
    train_dataset=tokenized_datasets["train"],
    eval_dataset=tokenized_datasets["eval"],
    tokenizer=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

#%%
# Train
print("\nStarting CV entity extraction training...")
train_result = trainer.train()
print("CV training complete.")

#%%
# Plot Training Loss
log_history = trainer.state.log_history
training_loss_epochs = [entry["epoch"] for entry in log_history if "loss" in entry]
training_loss_values = [entry["loss"] for entry in log_history if "loss" in entry]
eval_loss_epochs = [entry["epoch"] for entry in log_history if "eval_loss" in entry]
eval_loss_values = [entry["eval_loss"] for entry in log_history if "eval_loss" in entry]

if training_loss_values:
    plt.figure(figsize=(12, 6))
    
    plt.subplot(1, 2, 1)
    plt.plot(training_loss_epochs, training_loss_values, label="Training Loss", marker='.')
    if eval_loss_values:
        plt.plot(eval_loss_epochs, eval_loss_values, label="Evaluation Loss", marker='o')
    plt.title("CV Model: Training and Evaluation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    
    # Plot F1 scores
    plt.subplot(1, 2, 2)
    eval_f1_epochs = [entry["epoch"] for entry in log_history if "eval_f1" in entry]
    eval_f1_values = [entry["eval_f1"] for entry in log_history if "eval_f1" in entry]
    if eval_f1_values:
        plt.plot(eval_f1_epochs, eval_f1_values, label="Overall F1", marker='s', color='green')
        plt.title("CV Model: F1 Score Over Epochs")
        plt.xlabel("Epoch")
        plt.ylabel("F1 Score")
        plt.legend()
        plt.grid(True)
    
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/cv_loss_plot.png")
    print(f"CV loss plot saved to {OUTPUT_DIR}/cv_loss_plot.png")
    plt.show()
else:
    print("No training loss data found to plot.")

#%%
# Information about Best Model
print(f"\nBest CV model checkpoint saved within {OUTPUT_DIR}.")
print(f"The 'trainer.model' object holds the best CV model based on overall F1 score.")

#%%
# CV-specific Prediction Function
def predict_cv_entities(text, model, tokenizer, id2label):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.no_grad():
        logits = model(**inputs).logits

    predictions = torch.argmax(logits, dim=2)
    tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
    
    results = {"text": text, "entities": []}
    current_entity = None

    for token, pred_id in zip(tokens, predictions[0]):
        if token in [tokenizer.cls_token, tokenizer.sep_token, tokenizer.pad_token]:
            continue

        label = id2label[pred_id.item()]
        
        if label.startswith("B-"):
            if current_entity:
                results["entities"].append(current_entity)
            current_entity = {"label": label[2:], "text": token}
        elif label.startswith("I-"):
            if current_entity and current_entity["label"] == label[2:]:
                current_entity["text"] += token.replace("##", "")
            else:
                if current_entity:
                    results["entities"].append(current_entity)
                current_entity = {"label": label[2:], "text": token}
        else:
            if current_entity:
                results["entities"].append(current_entity)
            current_entity = None
            
    if current_entity:
        results["entities"].append(current_entity)
        
    # Clean up token spacing
    for entity in results["entities"]:
        entity["text"] = entity["text"].replace(" ##", "").replace("##", "")

    return results

#%%
# Group CV entities according to your extraction format
def group_cv_entities(entities):
    grouped_entities = {
        "personal_info": {},
        "skills": [],
        "experience": [],
        "education": [],
        "other": []
    }
    
    for entity in entities:
        label = entity["label"]
        text_value = entity["text"]
        
        if label == "NAME":
            grouped_entities["personal_info"]["name"] = text_value
        elif label == "EMAIL":
            grouped_entities["personal_info"]["email"] = text_value
        elif label == "PHONE":
            grouped_entities["personal_info"]["phone"] = text_value
        elif label == "TITLE":
            grouped_entities["personal_info"]["title"] = text_value
        elif label == "SKILL":
            grouped_entities["skills"].append({
                "text": text_value,
                "confidence": 1.0
            })
        elif label == "EXPERIENCE":
            grouped_entities["experience"].append({
                "text": text_value
            })
        elif label == "EDUCATION":
            grouped_entities["education"].append({
                "text": text_value
            })
        else:
            grouped_entities["other"].append({
                "text": text_value,
                "label": label
            })
    
    return grouped_entities

#%%
# Test CV Model
print("\n--- Testing the CV entity extraction model ---")
best_model = trainer.model
test_cv_text = """
John Smith Senior Software Engineer Mobile: +1-555-123-4567 Email: john.smith@email.com
PROFESSIONAL SUMMARY: Experienced Full Stack Developer with expertise in Python, JavaScript, React, and Node.js.
EDUCATION: B.Tech in Computer Science and Engineering MIT, Boston
EXPERIENCE: Senior Software Engineer at Google (2020-Present) Led development of ML-powered recommendation systems.
SKILLS: Python, JavaScript, React, Node.js, AWS, Docker, MongoDB
"""

cv_prediction_result = predict_cv_entities(test_cv_text, best_model, tokenizer, ID_TO_LABEL)
grouped_result = group_cv_entities(cv_prediction_result["entities"])

print("Raw CV entities:", json.dumps(cv_prediction_result, indent=2))
print("\nGrouped CV entities:", json.dumps(grouped_result, indent=2))

#%%
# Evaluate the Best CV Model
print("\nEvaluating the best CV model on the evaluation set...")
eval_results = trainer.evaluate()
print("\n--- Final CV Model Evaluation Results ---")
print(json.dumps(eval_results, indent=2))

with open(f"{OUTPUT_DIR}/cv_evaluation_summary.json", "w") as f:
    json.dump(eval_results, f, indent=4)
print(f"\nCV evaluation summary saved to {OUTPUT_DIR}/cv_evaluation_summary.json")
# %%
