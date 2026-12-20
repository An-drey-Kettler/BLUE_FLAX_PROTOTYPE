#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
synthetic_choi_generator.py — Generates a Choi-style synthetic dataset for segmentation testing.
PROJECT_BLUE_FLAX | Architect & Operator
"""
import json
import random

# Наборы предложений на разные темы
TOPICS = {
    "cats": [
        "Cats are furry animals.",
        "They like to sleep in sunny spots.",
        "Cats purr when they are happy.",
        "Many people keep cats as pets."
    ],
    "dogs": [
        "Dogs are loyal companions.",
        "They enjoy playing fetch in the park.",
        "Dogs bark to communicate.",
        "Training a dog requires patience."
    ],
    "space": [
        "The universe is vast and mysterious.",
        "Black holes have intense gravitational pull.",
        "Stars are born in nebulae.",
        "Space exploration fascinates humanity."
    ],
    "cooking": [
        "Cooking is a creative art.",
        "Fresh ingredients make a difference.",
        "Baking requires precise measurements.",
        "A good chef tastes as they go."
    ]
}

def generate_document(num_topics=None, sentences_per_topic=None):
    """Генерирует документ с вариативными позициями границ."""
    if num_topics is None:
        num_topics = random.randint(2, 4)
    if sentences_per_topic is None:
        sentences_per_topic = random.randint(3, 5)

    topics = random.sample(list(TOPICS.keys()), num_topics)
    sentences = []
    boundaries = []
    current_idx = 0

    connectors = [
        "However, let's consider another aspect.",
        "On the other hand, there is a different perspective.",
        "Thus, we can also look at this from a new angle.",
        "Moving on to a related topic,"
    ]

    for i, topic in enumerate(topics):
        boundaries.append(current_idx)
        if i > 0:
            sentences.append(random.choice(connectors))
            current_idx += 1

        n_sent = min(sentences_per_topic, len(TOPICS[topic]))
        for s in random.sample(TOPICS[topic], n_sent):
            sentences.append(s)
            current_idx += 1

    return sentences, boundaries

def generate_dataset(num_docs=10):
    """Генерирует датасет из нескольких документов."""
    dataset = []
    for i in range(num_docs):
        sentences, boundaries = generate_document()
        dataset.append({
            "id": f"doc_{i:02d}",
            "sentences": sentences,
            "boundaries": boundaries
        })
    return dataset

if __name__ == "__main__":
    print("[*] Generating synthetic Choi-style dataset...")
    random.seed(42)
    dataset = generate_dataset(10)
    
    with open("synthetic_choi_dataset.json", "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)
        
    print("[*] Dataset saved to synthetic_choi_dataset.json")
    print(f"[*] Total documents: {len(dataset)}")
    print(f"[*] Example boundaries: {dataset[0]['boundaries']}")

