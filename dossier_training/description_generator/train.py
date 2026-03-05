"""
Script de fine-tuning GPT-2 pour la génération de descriptions de produits mode.

Usage:
    python train.py

Le modèle fine-tuné sera sauvegardé dans ../../backend/models/description_generator/
"""
import json
import os
import torch
from transformers import (
    GPT2LMHeadModel,
    GPT2Tokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)
from datasets import Dataset

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(SCRIPT_DIR, "descriptions_dataset.json")
MODEL_OUTPUT_DIR = os.path.join(SCRIPT_DIR, "..", "..", "backend", "models", "description_generator")
BASE_MODEL = "gpt2"


def load_training_data():
    """Charge le dataset et formate chaque entrée avec le prompt structuré."""
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    texts = []
    for entry in data:
        category = entry["category"]
        subcategory = entry["subcategory"]
        for desc in entry["descriptions"]:
            text = (
                f"<|startoftext|>"
                f"[Catégorie: {category}] "
                f"[Sous-catégorie: {subcategory}] "
                f"{desc}"
                f"<|endoftext|>"
            )
            texts.append(text)
        for title in entry.get("titles", []):
            text = (
                f"<|startoftext|>"
                f"[Titre] [Catégorie: {category}] "
                f"[Sous-catégorie: {subcategory}] "
                f"{title}"
                f"<|endoftext|>"
            )
            texts.append(text)

    return texts


def tokenize_data(texts, tokenizer):
    """Tokenize les textes et crée un Dataset HuggingFace."""
    encodings = tokenizer(
        texts,
        truncation=True,
        max_length=150,
        padding="max_length",
        return_tensors="pt",
    )

    input_ids = encodings["input_ids"]
    attention_mask = encodings["attention_mask"]

    labels = input_ids.clone()
    labels[attention_mask == 0] = -100

    dataset = Dataset.from_dict({
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    })
    return dataset


def main():
    print("=" * 60)
    print("Fine-tuning GPT-2 pour descriptions de produits mode")
    print("=" * 60)

    print("\nChargement du tokenizer et du modèle de base...")
    tokenizer = GPT2Tokenizer.from_pretrained(BASE_MODEL)
    tokenizer.add_special_tokens({
        "bos_token": "<|startoftext|>",
        "eos_token": "<|endoftext|>",
        "pad_token": "<|pad|>",
    })

    model = GPT2LMHeadModel.from_pretrained(BASE_MODEL)
    model.resize_token_embeddings(len(tokenizer))

    print("Chargement du dataset...")
    texts = load_training_data()
    print(f"  {len(texts)} descriptions chargées")

    dataset = tokenize_data(texts, tokenizer)

    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size

    generator = torch.Generator().manual_seed(42)
    train_indices, val_indices = torch.utils.data.random_split(
        range(len(dataset)), [train_size, val_size], generator=generator
    )

    train_dataset = dataset.select(train_indices.indices)
    val_dataset = dataset.select(val_indices.indices)

    print(f"  Train: {len(train_dataset)} | Val: {len(val_dataset)}")

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )

    os.makedirs(MODEL_OUTPUT_DIR, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=MODEL_OUTPUT_DIR,
        num_train_epochs=30,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        warmup_steps=50,
        learning_rate=5e-4,
        weight_decay=0.01,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        fp16=torch.cuda.is_available(),
        report_to="none",
        seed=42,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
    )

    print("\nDébut de l'entraînement...")
    print("=" * 60)
    trainer.train()

    print(f"\nSauvegarde du modèle dans {MODEL_OUTPUT_DIR}...")
    trainer.save_model(MODEL_OUTPUT_DIR)
    tokenizer.save_pretrained(MODEL_OUTPUT_DIR)

    print("=" * 60)
    print("Entraînement terminé !")
    print(f"Modèle sauvegardé dans : {MODEL_OUTPUT_DIR}")
    print("=" * 60)

    print("\nTest de génération de descriptions...")
    test_prompts = [
        "<|startoftext|>[Catégorie: Vêtements] [Sous-catégorie: Robes]",
        "<|startoftext|>[Catégorie: Chaussures] [Sous-catégorie: Baskets]",
        "<|startoftext|>[Catégorie: Accessoires] [Sous-catégorie: Sacs à main]",
    ]

    print("\nTest de génération de titres...")
    title_prompts = [
        "<|startoftext|>[Titre] [Catégorie: Vêtements] [Sous-catégorie: Robes]",
        "<|startoftext|>[Titre] [Catégorie: Chaussures] [Sous-catégorie: Baskets]",
        "<|startoftext|>[Titre] [Catégorie: Accessoires] [Sous-catégorie: Sacs à main]",
    ]
    test_prompts = test_prompts + title_prompts

    model.eval()
    for prompt in test_prompts:
        input_ids = tokenizer.encode(prompt, return_tensors="pt")
        if torch.cuda.is_available():
            input_ids = input_ids.to("cuda")

        with torch.no_grad():
            output = model.generate(
                input_ids,
                max_new_tokens=80,
                temperature=0.8,
                top_p=0.9,
                top_k=50,
                do_sample=True,
                repetition_penalty=1.2,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        generated = tokenizer.decode(output[0], skip_special_tokens=False)
        generated = generated.replace("<|startoftext|>", "").replace("<|endoftext|>", "").strip()
        print(f"\n  Prompt: {prompt}")
        print(f"  Généré: {generated}")


if __name__ == "__main__":
    main()
