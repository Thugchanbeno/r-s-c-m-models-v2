#%%
import json 
import matplotlib.pyplot as plt
import numpy as np
import torch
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
# --- Configuration ---
MODEL_CHECKPOINT = "distilbert-base-uncased"
LABEL_LIST = ["O", "B-SKILL", "I-SKILL"]
LABEL_TO_ID = {label: i for i, label in enumerate(LABEL_LIST)}
ID_TO_LABEL = {i: label for i, label in enumerate(LABEL_LIST)}
OUTPUT_DIR = "FINAL_NLP_MODEL" 
TRAIN_FILE = "train.txt"
EVAL_FILE = "eval.txt"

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
                try:
                    label_ids.append(LABEL_TO_ID[label_sequence[word_idx]])
                except (IndexError, KeyError): # Combined exception handling
                    label_ids.append(LABEL_TO_ID["O"])
            else:
                if previous_word_idx < len(label_sequence):
                    original_label_for_word = label_sequence[previous_word_idx]
                    if original_label_for_word == "B-SKILL":
                        label_ids.append(LABEL_TO_ID["I-SKILL"])
                    elif original_label_for_word == "I-SKILL":
                        label_ids.append(LABEL_TO_ID["I-SKILL"])
                    else:
                        label_ids.append(LABEL_TO_ID["O"])
                else:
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
    overall_accuracy = accuracy_score(true_labels, true_predictions)
    
    results = {
        "precision": report_dict["weighted avg"]["precision"],
        "recall": report_dict["weighted avg"]["recall"],
        "f1": report_dict["weighted avg"]["f1-score"],
        "accuracy": overall_accuracy
    }
    
    if "SKILL" in report_dict:
        results["SKILL_precision"] = report_dict["SKILL"]["precision"]
        results["SKILL_recall"] = report_dict["SKILL"]["recall"]
        results["SKILL_f1"] = report_dict["SKILL"]["f1-score"]
        results["SKILL_support"] = report_dict["SKILL"]["support"]
    else:
        results["SKILL_precision"] = 0.0
        results["SKILL_recall"] = 0.0
        results["SKILL_f1"] = 0.0
        results["SKILL_support"] = 0
    return results

#%%
# --- 5. Training Arguments ---
args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=20, 
    weight_decay=0.01,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="SKILL_f1",
    save_total_limit=2,
    logging_strategy="epoch",
    # report_to="tensorboard", 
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
def predict_ner_refined(text, model_to_use, tokenizer_to_use, current_label_list):
    model_to_use.eval()
    device = model_to_use.device
    current_id_to_label = {i: label for i, label in enumerate(current_label_list)}

    encoding = tokenizer_to_use(
        text, return_tensors="pt", truncation=True, is_split_into_words=False,
        padding="max_length", max_length=512
    )
    input_ids = encoding["input_ids"].to(device)
    attention_mask = encoding["attention_mask"].to(device)

    with torch.no_grad():
        outputs = model_to_use(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits
        predictions = torch.argmax(logits, dim=-1).squeeze().tolist()

    tokens = tokenizer_to_use.convert_ids_to_tokens(input_ids.squeeze().tolist())
    
    actual_tokens, actual_predictions = [], []
    for token, pred_id in zip(tokens, predictions):
        if token == tokenizer_to_use.pad_token: break
        if token not in [tokenizer_to_use.cls_token, tokenizer_to_use.sep_token]:
            actual_tokens.append(token)
            actual_predictions.append(pred_id)

    skills, current_skill_tokens = [], []
    for token, pred_id in zip(actual_tokens, actual_predictions):
        label = current_id_to_label.get(pred_id, "O")
        if label == "B-SKILL":
            if current_skill_tokens: skills.append(tokenizer_to_use.convert_tokens_to_string(current_skill_tokens))
            current_skill_tokens = [token]
        elif label == "I-SKILL":
            if current_skill_tokens: current_skill_tokens.append(token)
            # else: current_skill_tokens = [token] # Optional: Start skill on I-SKILL if no B-SKILL
        else:
            if current_skill_tokens: skills.append(tokenizer_to_use.convert_tokens_to_string(current_skill_tokens))
            current_skill_tokens = []
    if current_skill_tokens: skills.append(tokenizer_to_use.convert_tokens_to_string(current_skill_tokens))

    token_labels_detailed = [(token, current_id_to_label.get(pred_id, "O")) for token, pred_id in zip(actual_tokens, actual_predictions)]
    return skills, token_labels_detailed

#%%
# --- 12. Example Usage of Prediction ---
# Using the model directly from the trainer:
loaded_model_for_pred = trainer.model
loaded_tokenizer_for_pred = tokenizer

# Or, load from a saved directory (example):
# model_path_example = f"{OUTPUT_DIR}/checkpoint-XXXX" # Replace XXXX with actual checkpoint number
# loaded_model_for_pred = AutoModelForTokenClassification.from_pretrained(model_path_example)
# loaded_tokenizer_for_pred = AutoTokenizer.from_pretrained(model_path_example)

test_text_1 = (
    "Develop a digital platform using Software Development and Construction Knowledge to manage ongoing construction projects, "
    "track progress, and manage resources efficiently. The project will also require UX Design, Agile Project Management, and API Integration."
)
extracted_skills_1, token_labels_1 = predict_ner_refined(
    test_text_1, loaded_model_for_pred, loaded_tokenizer_for_pred, LABEL_LIST
)
print("\n--- Test Prediction 1 ---")
print(f"Text: {test_text_1}")
print(f"Extracted skills: {extracted_skills_1}")
# print("Token labels (condensed):") # Optional: for more detail
# for token, label in token_labels_1:
#     if label != "O": print(f"  {token}: {label}")

#%%
test_text_2 = "We need experts in Machine Learning, Python programming, and advanced Data Analysis."
extracted_skills_2, _ = predict_ner_refined( # Ignoring token_labels_2 for brevity
    test_text_2, loaded_model_for_pred, loaded_tokenizer_for_pred, LABEL_LIST
)
print("\n--- Test Prediction 2 ---")
print(f"Text: {test_text_2}")
print(f"Extracted skills: {extracted_skills_2}")

#%%
# --- 13. Evaluate the Best Model on the Evaluation Set ---
print("\nEvaluating the best model on the evaluation set...")
if trainer.eval_dataset:
    eval_results = trainer.evaluate(eval_dataset=tokenized_datasets["eval"])
    print("\n--- Evaluation Results ---")
    for key, value in eval_results.items():
        if isinstance(value, float):
            print(f"{key.replace('eval_', '').capitalize()}: {value:.4f}")
        else:
            print(f"{key.replace('eval_', '').capitalize()}: {value}")
    # Optional: Save evaluation results to a JSON file
    with open(f"{OUTPUT_DIR}/evaluation_summary.json", "w") as f:
        json.dump(eval_results, f, indent=4)
    print(f"\nEvaluation summary saved to {OUTPUT_DIR}/evaluation_summary.json")
else:
    print("No evaluation dataset found in the trainer for formal evaluation.")

# %%
