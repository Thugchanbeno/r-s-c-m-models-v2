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
OUTPUT_DIR = "PROJECT_SKILL_EXTRACTION_MODEL"
TRAIN_FILE = "projects_train.txt"  
EVAL_FILE = "projects_eval.txt"    

# Focused skill extraction labels for project descriptions
LABEL_LIST = [
    "O",
    "B-SKILL", "I-SKILL",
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
    print("Project Datasets loaded successfully:")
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
                label_ids.append(LABEL_TO_ID[label_sequence[word_idx]])
            else:
                original_label = label_sequence[previous_word_idx]
                if original_label.startswith("B-"):
                    label_ids.append(LABEL_TO_ID["I-" + original_label[2:]])
                else:
                    label_ids.append(LABEL_TO_ID[original_label])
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
# Compute Metrics - Project skill focused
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
    
    # Add SKILL-specific metrics
    if "SKILL" in report_dict:
        results["SKILL_f1"] = report_dict["SKILL"]["f1-score"]
        results["SKILL_precision"] = report_dict["SKILL"]["precision"]
        results["SKILL_recall"] = report_dict["SKILL"]["recall"]
            
    return results

#%%
# Training Arguments - optimized for project skill extraction
args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    learning_rate=3e-5,  # Higher learning rate for focused skill extraction
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=20,  # Fewer epochs for focused task
    weight_decay=0.01,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="SKILL_f1",  # Focus on SKILL F1 score
    greater_is_better=True,
    save_total_limit=2,
    logging_strategy="epoch",
    warmup_steps=300,  # Less warmup for focused task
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
print("\nStarting project skill extraction training...")
train_result = trainer.train()
print("Project training complete.")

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
    plt.title("Project Model: Training and Evaluation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    
    # Plot SKILL F1 scores
    plt.subplot(1, 2, 2)
    skill_f1_epochs = [entry["epoch"] for entry in log_history if "eval_SKILL_f1" in entry]
    skill_f1_values = [entry["eval_SKILL_f1"] for entry in log_history if "eval_SKILL_f1" in entry]
    if skill_f1_values:
        plt.plot(skill_f1_epochs, skill_f1_values, label="SKILL F1 Score", marker='s', color='green')
        plt.title("Project Model: SKILL F1 Score Over Epochs")
        plt.xlabel("Epoch")
        plt.ylabel("SKILL F1 Score")
        plt.legend()
        plt.grid(True)
    
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/project_loss_plot.png")
    print(f"Project loss plot saved to {OUTPUT_DIR}/project_loss_plot.png")
    plt.show()
else:
    print("No training loss data found to plot.")

#%%
# Information about Best Model
print(f"\nBest project model checkpoint saved within {OUTPUT_DIR}.")
print(f"The 'trainer.model' object holds the best project model based on SKILL F1 score.")

#%%
# Project-specific Prediction Function
def predict_project_skills(text, model, tokenizer, id2label):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.no_grad():
        logits = model(**inputs).logits

    predictions = torch.argmax(logits, dim=2)
    tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
    
    results = {"text": text, "skills": []}
    current_entity = None

    for token, pred_id in zip(tokens, predictions[0]):
        if token in [tokenizer.cls_token, tokenizer.sep_token, tokenizer.pad_token]:
            continue

        label = id2label[pred_id.item()]
        
        if label.startswith("B-SKILL"):
            if current_entity:
                results["skills"].append(current_entity["text"])
            current_entity = {"text": token}
        elif label.startswith("I-SKILL"):
            if current_entity:
                current_entity["text"] += token.replace("##", "")
            else:
                current_entity = {"text": token}
        else:
            if current_entity:
                results["skills"].append(current_entity["text"])
            current_entity = None
            
    if current_entity:
        results["skills"].append(current_entity["text"])
        
    # Clean up token spacing
    results["skills"] = [skill.replace(" ##", "").replace("##", "") for skill in results["skills"]]
    # Remove duplicates while preserving order
    seen = set()
    unique_skills = []
    for skill in results["skills"]:
        if skill not in seen:
            seen.add(skill)
            unique_skills.append(skill)
    results["skills"] = unique_skills

    return results

#%%
# Test Project Model
print("\n--- Testing the project skill extraction model ---")
best_model = trainer.model
test_project_text = """
We are looking for a Full Stack Developer to join our team for an exciting e-commerce platform project.
REQUIRED SKILLS: Strong proficiency in Python and JavaScript. Experience with React and Node.js frameworks.
Knowledge of PostgreSQL and MongoDB databases. Familiarity with Docker and Kubernetes for containerization.
Understanding of RESTful APIs and GraphQL. Experience with Git version control.
Knowledge of Agile development methodologies. Understanding of machine learning concepts.
Experience with AWS cloud services. Proficiency in HTML, CSS, and responsive design.
"""

project_prediction_result = predict_project_skills(test_project_text, best_model, tokenizer, ID_TO_LABEL)
print("Project skills extracted:", json.dumps(project_prediction_result, indent=2))

#%%
# Evaluate the Best Project Model
print("\nEvaluating the best project model on the evaluation set...")
eval_results = trainer.evaluate()
print("\n--- Final Project Model Evaluation Results ---")
print(json.dumps(eval_results, indent=2))

with open(f"{OUTPUT_DIR}/project_evaluation_summary.json", "w") as f:
    json.dump(eval_results, f, indent=4)
print(f"\nProject evaluation summary saved to {OUTPUT_DIR}/project_evaluation_summary.json")