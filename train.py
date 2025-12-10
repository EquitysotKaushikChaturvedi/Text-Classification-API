# train.py
import os, json
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
import numpy as np
import evaluate

MODEL_NAME = "distilbert-base-uncased"# pre-trained model
OUT_DIR = "distilbert-finetuned"# output directory
TRAIN_CSV = "train.csv" # training data
VALID_CSV = "valid.csv" # validation data
MAX_LENGTH = 128# max sequence length
NUM_EPOCHS = 3 # number of training epochs
BATCH_SIZE = 16 # batch size

# --- Main Function ---#

def main():
    # load csv files
    data = load_dataset("csv", data_files={"train": TRAIN_CSV, "validation": VALID_CSV})
    # build label mapping (string labels -> ids)
    labels = sorted(set(data["train"]["label"]))
    label2id = {l: i for i, l in enumerate(labels)}
    id2label = {i: l for l, i in label2id.items()}
    print("Detected labels:", label2id)

    def map_labels(example):
        example["label"] = label2id[example["label"]]
        return example

#- -- Map labels ---#

    data = data.map(map_labels)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def preprocess(batch):
        return tokenizer(batch["text"], truncation=True, padding="max_length", max_length=MAX_LENGTH)

    tokenized = data.map(preprocess, batched=True)

    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=len(labels))

    metric = evaluate.load("accuracy")
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {"accuracy": float(metric.compute(predictions=preds, references=labels)["accuracy"])}

#- -- Training Arguments and Trainer ---#


    training_args = TrainingArguments(
        output_dir=OUT_DIR,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE*2,
        evaluation_strategy="epoch",
        num_train_epochs=NUM_EPOCHS,
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        save_total_limit=2,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        tokenizer=tokenizer,
        compute_metrics=compute_metrics
    )

    trainer.train()
    trainer.save_model(OUT_DIR)
    tokenizer.save_pretrained(OUT_DIR)

    # save mapping
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "label2id.json"), "w", encoding="utf-8") as f:
        json.dump(label2id, f, ensure_ascii=False, indent=2)
    with open(os.path.join(OUT_DIR, "id2label.json"), "w", encoding="utf-8") as f:
        json.dump(id2label, f, ensure_ascii=False, indent=2)

    print("Saved fine-tuned model to", OUT_DIR)

if __name__ == "__main__":
    main()
