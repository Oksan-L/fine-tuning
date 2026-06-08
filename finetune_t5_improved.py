# finetune_t5_improved.py
# Покращена версія скрипта тренування mT5 для витягування навичок з вакансій

import numpy as np
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
)
import evaluate

# ─── Конфігурація ──────────────────────────────────────────────────────────────

MODEL_NAME = "google/mt5-small"
OUTPUT_DIR = "./mt5_skills_finetuned_v2"

# ЗМІНА 1: збільшено max_target_length з 64 до 128.
# У датасеті є мітки типу "Java, Java Core, Collections, Multithreading, ..."
# з 30+ навичок — вони легко перевищують 64 токени і будуть зрізані,
# що навчає модель генерувати неповні списки.
MAX_INPUT_LENGTH = 512
MAX_TARGET_LENGTH = 128

# ─── Префікс-промпт ────────────────────────────────────────────────────────────

# ЗМІНА 2: більш конкретний та консистентний промпт.
# Для T5/mT5 важливо, щоб prefix чітко описував задачу.
# Символ ":" в кінці — стандартний патерн для T5-family моделей.
PREFIX = "Витягни навички із вакансії: "

# ─── Препроцесинг ──────────────────────────────────────────────────────────────

def preprocess_examples(examples, tokenizer):
    inputs = [PREFIX + t for t in examples["text"]]

    # ЗМІНА 3: прибрано padding="max_length" з токенізатора.
    # Замість цього DataCollatorForSeq2Seq сам дінамічно підбирає паддінг
    # до найдовшого прикладу в батчі. Це в 2-4 рази прискорює навчання на CPU
    # і знижує споживання пам'яті.
    model_inputs = tokenizer(
        inputs,
        max_length=MAX_INPUT_LENGTH,
        truncation=True,
        padding=False,  # паддінг делегуємо DataCollatorForSeq2Seq
    )

    # ЗМІНА 4: замість застарілого as_target_tokenizer() використовуємо text_target=.
    # as_target_tokenizer() видалено з нових версій transformers і викликає
    # попередження або помилку.
    labels = tokenizer(
        text_target=examples["skills"],
        max_length=MAX_TARGET_LENGTH,
        truncation=True,
        padding=False,
    )

    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

# ─── Метрика ROUGE ─────────────────────────────────────────────────────────────

# ЗМІНА 5: додано обрахунок ROUGE під час валідації.
# Без метрики eval показує лише loss, який важко інтерпретувати.
# ROUGE-1 і ROUGE-2 покажуть, наскільки схожі передбачені навички на еталонні.
rouge = evaluate.load("rouge")

def compute_metrics(eval_preds):
    preds, labels = eval_preds
    if isinstance(preds, tuple):
        preds = preds[0]

    # Замінюємо від'ємні значення в preds (теж можуть бути -100)
    preds = np.where(preds >= 0, preds, tokenizer_global.pad_token_id)
    labels = np.where(labels != -100, labels, tokenizer_global.pad_token_id)

    decoded_preds = tokenizer_global.batch_decode(preds, skip_special_tokens=True)
    decoded_labels = tokenizer_global.batch_decode(labels, skip_special_tokens=True)

    decoded_preds = [p.strip() for p in decoded_preds]
    decoded_labels = [l.strip() for l in decoded_labels]

    result = rouge.compute(
        predictions=decoded_preds,
        references=decoded_labels,
        use_stemmer=False,
    )
    return {
        "rouge1": round(result["rouge1"], 4),
        "rouge2": round(result["rouge2"], 4),
        "rougeL": round(result["rougeL"], 4),
    }

# ─── Головна функція ───────────────────────────────────────────────────────────

# Глобальна змінна токенайзера для використання в compute_metrics
tokenizer_global = None

def main():
    global tokenizer_global

    # ЗМІНА 6: повернено правильні файли train/valid (відібрані вручну),
    # а не сирі formatted_jobs*.csv.
    # Для навчання треба якісна анотація, а не максимальна кількість.
    # Сирі CSV можна використати після їхньої перевірки і очищення.
    dataset = load_dataset(
        "csv",
        data_files={
            "train": "data/train.csv",
            "validation": "data/valid.csv",
        }
    )

    # ЗМІНА 7: AutoTokenizer і AutoModelForSeq2SeqLM замість T5-specific класів.
    # Це більш гнучко — якщо захочете змінити модель (наприклад, на mt5-base),
    # достатньо змінити MODEL_NAME без правки імпортів.
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer_global = tokenizer
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

    tokenized = dataset.map(
        lambda ex: preprocess_examples(ex, tokenizer),
        batched=True,
        remove_columns=dataset["train"].column_names,
    )

    # DataCollatorForSeq2Seq тепер реально робить паддінг (бо в токенізаторі padding=False)
    data_collator = DataCollatorForSeq2Seq(
        tokenizer,
        model=model,
        pad_to_multiple_of=8,  # невелика оптимізація пам'яті
    )

    training_args = Seq2SeqTrainingArguments(
        output_dir=OUTPUT_DIR,

        # ЗМІНА 8: eval_strategy (нова назва параметра) замість evaluation_strategy.
        # Тепер валідація проводиться після кожної епохи — можна бачити,
        # чи росте ROUGE і де починається перенавчання.
        eval_strategy="epoch",
        save_strategy="epoch",

        # ЗМІНА 9: load_best_model_at_end=True + метрика для вибору кращої моделі.
        # Після тренування автоматично завантажується чекпоінт з найкращим rouge1,
        # а не просто останній.
        load_best_model_at_end=True,
        metric_for_best_model="rouge1",
        greater_is_better=True,

        num_train_epochs=20,  # більше, бо EarlyStopping зупинить вчасно

        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,

        # ЗМІНА 10: трохи нижчий learning rate (3e-4 замість 5e-5).
        # mT5-small — це багатомовна модель, і дрібніший LR стабілізує навчання
        # на маленькому датасеті.
        learning_rate=3e-4,

        # ЗМІНА 11: warmup_ratio для плавного старту.
        # Перші 10% кроків LR лінійно зростає від 0 — зменшує нестабільність
        # на початку навчання.
        warmup_ratio=0.1,

        # ЗМІНА 12: weight_decay для регуляризації.
        # Допомагає уникнути перенавчання на маленькому датасеті.
        weight_decay=0.01,

        predict_with_generate=True,  # потрібно для compute_metrics
        generation_max_length=MAX_TARGET_LENGTH,

        fp16=False,  # CPU не підтримує fp16
        logging_steps=10,
        report_to="none",  # вимикаємо wandb/tensorboard якщо не потрібні
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,

        # ЗМІНА 13: EarlyStoppingCallback.
        # Якщо rouge1 не покращується 3 епохи підряд — навчання зупиняється.
        # Це запобігає перенавчанню і економить час.
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )

    trainer.train()

    # Зберігаємо найкращу модель (вже завантажена через load_best_model_at_end)
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)

    print("\n✅ Тренування завершено. Модель збережена у:", OUTPUT_DIR)

    # Виводимо фінальні метрики на validation
    eval_results = trainer.evaluate()
    print("\n📊 Фінальні метрики на validation:")
    for k, v in eval_results.items():
        if not k.startswith("eval_runtime"):
            print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")


if __name__ == "__main__":
    main()
