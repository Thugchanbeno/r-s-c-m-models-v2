#%%
import json 
import matplotlib.pyplot as plt
import numpy as np
import torch
import re
from datasets import Dataset, DatasetDict 
from seqeval.metrics import classification_report, accuracy_score
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    Trainer,
    TrainingArguments,
)

#%%
MODEL_CHECKPOINT = "distilbert-base-uncased"
OUTPUT_DIR = "CV_ENTITY_EXTRACTION_MODEL" # New output directory for the new model
TRAIN_FILE = "train.txt"
EVAL_FILE = "eval.txt"

# --- MODIFIED: Expanded LABEL_LIST for all CV entities ---
LABEL_LIST = [
    "O",
    "B-NAME", "I-NAME",
    "B-TITLE", "I-TITLE",
    "B-EMAIL", "I-EMAIL",
    "B-PHONE", "I-PHONE",
    "B-SKILL", "I-SKILL",
    "B-EXPERIENCE", "I-EXPERIENCE",
    "B-EDUCATION", "I-EDUCATION",
]
LABEL_TO_ID = {label: i for i, label in enumerate(LABEL_LIST)}
ID_TO_LABEL = {i: label for i, label in enumerate(LABEL_LIST)}

#%%
# --- 1. Load and Parse Data ---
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
                    current_labels.append("O") # Default to O if label is missing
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
    print("Datasets loaded successfully:")
    print(raw_datasets)
    print("First training example:", raw_datasets["train"][0])
except FileNotFoundError:
    print(f"Error: Ensure '{TRAIN_FILE}' and '{EVAL_FILE}' exist in the current directory.")

#%%
# --- 2. Tokenizer and Model ---
tokenizer = AutoTokenizer.from_pretrained(MODEL_CHECKPOINT)
model = AutoModelForTokenClassification.from_pretrained(
    MODEL_CHECKPOINT, num_labels=len(LABEL_LIST), id2label=ID_TO_LABEL, label2id=LABEL_TO_ID
)

#%%
# --- 3. Tokenize and Align Labels ---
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
                # This logic correctly handles sub-tokens for any entity type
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
# --- 4. Compute Metrics ---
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
    
    # Add metrics for each entity type found in the report
    for label, metrics in report_dict.items():
        if isinstance(metrics, dict) and 'f1-score' in metrics:
            results[f"{label}_f1"] = metrics["f1-score"]
            results[f"{label}_precision"] = metrics["precision"]
            results[f"{label}_recall"] = metrics["recall"]
            
    return results

#%%
# --- 5. Training Arguments ---
args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    learning_rate=3e-5, # Slightly higher learning rate can be good for NER
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=20, # 15-20 is a good range to start
    weight_decay=0.01,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1", # Use the overall weighted F1 score
    greater_is_better=True,
    save_total_limit=2,
    logging_strategy="epoch",
)

#%%
# --- 6. Data Collator ---
data_collator = DataCollatorForTokenClassification(tokenizer=tokenizer)

#%%
# --- 7. Trainer ---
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
# --- 8. Train ---
print("\nStarting training...")
train_result = trainer.train()
print("Training complete.")

#%%
# --- 9. Plot Training Loss ---
log_history = trainer.state.log_history
training_loss_epochs = [entry["epoch"] for entry in log_history if "loss" in entry]
training_loss_values = [entry["loss"] for entry in log_history if "loss" in entry]
eval_loss_epochs = [entry["epoch"] for entry in log_history if "eval_loss" in entry]
eval_loss_values = [entry["eval_loss"] for entry in log_history if "eval_loss" in entry]

if training_loss_values:
    plt.figure(figsize=(10, 5))
    plt.plot(training_loss_epochs, training_loss_values, label="Training Loss", marker='.')
    if eval_loss_values:
        plt.plot(eval_loss_epochs, eval_loss_values, label="Evaluation Loss", marker='o')
    plt.title("Training and Evaluation Loss Over Epochs")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    max_epoch = 0
    if training_loss_epochs: max_epoch = max(max_epoch, training_loss_epochs[-1])
    if eval_loss_epochs: max_epoch = max(max_epoch, eval_loss_epochs[-1])
    plt.xticks(np.arange(0, max_epoch + 1, step=max(1.0, round(max_epoch/10)))) 
    plt.legend()
    plt.grid(True)
    plt.savefig(f"{OUTPUT_DIR}/loss_plot.png")
    print(f"Loss plot saved to {OUTPUT_DIR}/loss_plot.png")
    plt.show()
else:
    print("No training loss data found to plot.")

#%%
# --- 10. Information about Best Model ---
print(f"\nBest model checkpoint saved within {OUTPUT_DIR}.")
print(f"The 'trainer.model' object holds the best model based on 'SKILL_f1'.")
# To explicitly save the best model to a specific final directory (optional):
# final_model_dir = f"{OUTPUT_DIR}/final_best_model_explicit_save"
# trainer.save_model(final_model_dir)
# tokenizer.save_pretrained(final_model_dir)
# print(f"Best model also explicitly saved to {final_model_dir}")

#%%
# --- 11. Prediction Function ---
def predict_entities(text, model, tokenizer, id2label):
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
            else: # If an I- tag appears without a B- tag, treat it as a B- tag
                if current_entity:
                    results["entities"].append(current_entity)
                current_entity = {"label": label[2:], "text": token}
        else: # Label is "O"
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
# --- 12. Example Usage of Prediction ---
print("\n--- Testing the best model ---")
best_model = trainer.model
test_cv_text = """
KALYAN DAS Full Stack Developer Mobile: +91-8910461642 Email: kalyandas512@gmail.com
PROFESSIONAL SUMMARY: Experienced Full Stack Developer with a strong background in developing scalable web applications using React and Node.js.
EDUCATION: B.Tech in Computer Science and Engineering MAKAUT, West Bengal
"""
prediction_result = predict_entities(test_cv_text, best_model, tokenizer, ID_TO_LABEL)
print(json.dumps(prediction_result, indent=2))


#%%
# --- 13. Evaluate the Best Model on the Evaluation Set ---
print("\nEvaluating the best model on the evaluation set...")
eval_results = trainer.evaluate()
print("\n--- Final Evaluation Results ---")
print(json.dumps(eval_results, indent=2))

with open(f"{OUTPUT_DIR}/evaluation_summary.json", "w") as f:
    json.dump(eval_results, f, indent=4)
print(f"\nEvaluation summary saved to {OUTPUT_DIR}/evaluation_summary.json")

# %%
