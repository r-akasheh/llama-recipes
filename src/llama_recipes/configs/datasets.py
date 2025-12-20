# Copyright (c) Meta Platforms, Inc. and affiliates.
# This software may be used and distributed according to the terms of the Llama 2 Community License Agreement.

from dataclasses import dataclass


@dataclass
class samsum_dataset:
    dataset: str =  "samsum_dataset"
    train_split: str = "train"
    test_split: str = "validation"


@dataclass
class grammar_dataset:
    dataset: str = "grammar_dataset"
    train_split: str = "src/llama_recipes/datasets/grammar_dataset/gtrain_10k.csv"
    test_split: str = "src/llama_recipes/datasets/grammar_dataset/grammar_validation.csv"


@dataclass
class alpaca_dataset:
    dataset: str = "alpaca_dataset"
    train_split: str = "train"
    test_split: str = "val"
    data_path: str = "src/llama_recipes/datasets/alpaca_data.json"

@dataclass
class custom_dataset:
    dataset: str = "custom_dataset"
    file: str = "recipes/quickstart/finetuning/datasets/custom_dataset.py"
    train_split: str = "train"
    test_split: str = "test"
    data_path: str = ""
    answer_type: str = 'sentence' # sentence/word/explanation
    question_key: str = 'edge-new' # edge-new/edge-old/face-new/face-old
    latent_mode: str = 'all' # all = z + h, z = z only, h = h only
    num_images: int = 1 ## number of images used from every trajectory (maximum 1500)
    num_history_images: int = 1 ## number of history images used from every trajectory (maximum 1500)
    imagined_steps: int = 0 ## number of imagined steps, default is 0 (no imagined steps), the maximum is num_images - 1
    stride_size: int = 60 ## the chunk size of the trajectory
    sample_size: int = 0 ## 0 means all the sample, otherwise only feed the number of samples into the model
    start_index: int = 0 ## the starting index of the trajectory
    
@dataclass
class llamaguard_toxicchat_dataset:
    dataset: str = "llamaguard_toxicchat_dataset"
    train_split: str = "train"
    test_split: str = "test"

@dataclass
class robocasa_dataset:
    dataset: str = "robocasa_dataet"
    file: str = "recipes/quickstart/finetuning/datasets/robocasa_dataset.py"
    data_path: str = "recipes/quickstart/finetuing/datasets/robocasa_data"
    train_split: str = "train"
    test_split: str = "test"