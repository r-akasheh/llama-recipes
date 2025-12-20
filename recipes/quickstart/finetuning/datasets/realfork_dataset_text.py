import h5py
import datasets
from datasets import SplitGenerator
from PIL import Image
import io
import numpy as np
import json
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import time
import copy
import torch
from datasets import load_dataset
import imageio
import os
from concurrent.futures import ThreadPoolExecutor
from torchvision import transforms
import random



def check_header(targets,seq):
    for i in range(len(seq)-3):
        if seq[i:i+3] in targets:
            return True
    return False
def replace_target(target,seq):
    for i in range(len(seq)-3):
        if seq[i:i+3] == target:
            seq[i],seq[i+1],seq[i+2] = -100,-100,-100
          
    return seq

def tokenize_dialogs(dialogs, images = None,states = None, actions = None,  is_first = None, is_terminal=None,lengths = None, processor=None, labels = None):
    text_prompt = processor.apply_chat_template(dialogs)
    batch = processor(text=text_prompt,padding = True, return_tensors="pt")
    if labels is not None:
        batch["labels"] = labels
        return batch
    label_list = []
    for i in range(len(batch["input_ids"])):
        dialog_tokens = batch["input_ids"][i].tolist()
        
        labels = copy.copy(dialog_tokens)
        eot_indices = [i for i,n in enumerate(labels) if n == 128009]
        last_idx = 0
        # system prompt header "<|start_header_id|>system<|end_header_id|>" has been tokenized to [128006, 9125, 128007]
        # user prompt header "<|start_header_id|>user<|end_header_id|>" has been tokenized to [128006, 882, 128007]
        prompt_header_seqs = [[128006, 9125, 128007],[128006, 882, 128007]]
        for n, idx in enumerate(eot_indices):
            current_seq = labels[last_idx:idx+1]
            if check_header(prompt_header_seqs,current_seq):
                # found prompt header, indicating that this seq should be masked
                labels[last_idx:idx+1] = [-100] * (idx-last_idx+1)
            else:
                last_idx = idx+1
            #  Mask all the assistant header prompt <|start_header_id|>assistant<|end_header_id|>, which has been tokenized to [128006, 78191, 128007]
        assistant_header_seq = [128006, 78191, 128007]
        labels= replace_target(assistant_header_seq,labels)
    
        # Mask the padding token and image token 128256 
        for i in range(len(labels)):
            if labels[i] == processor.tokenizer.pad_token_id or labels[i] == 128256: #  128256 is image token index
                labels[i] = -100
        label_list.append(labels)
    batch["labels"] = torch.tensor(label_list) 
    return batch

class HDF5VQADataset(datasets.GeneratorBasedBuilder):
    """Custom Dataset for VQA-like tasks from HDF5 files."""
    VERSION = datasets.Version(f"1.0.{int(time.time())}")

    def __init__(self, answer_type, question_key, *args, **kwargs):
        
        self.answer_type = answer_type
        self.question_key = question_key
        super().__init__(*args, **kwargs)
      
        

    def _info(self):
        return datasets.DatasetInfo(
            description="A VQA-like dataset constructed from HDF5 files containing robot trajectories.",
            features=datasets.Features({
                'question': datasets.Value('string'),
                "answer": datasets.Value('string'),
            }),
            
            supervised_keys=None,
            homepage="",
            citation="",
        )

    def _split_generators(self, dl_manager):
        # Define the splits based on provided HDF5 files
        # Expecting data_files to have 'train', 'validation', 'test' keys
        data_files = self.config.data_files
        for key in data_files:
            path = data_files[key][0].split('/')[:-1]
        question_path =  os.path.join("/".join(path),'questions.json')
        answer_path = os.path.join("/".join(path),'answers.json')
        if 'train' in data_files:
            keyword = 'train'
        else: 
            keyword = 'test'

        return [
            SplitGenerator(
                name=keyword,
                gen_kwargs={"hdf5_paths": data_files[keyword],
                            "question_path": question_path,
                            'answer_path': answer_path,
                            'answer_type': self.answer_type,
                            'question_key': self.question_key,
                            }
            )]



    def _generate_examples(self, hdf5_paths, question_path = None,  answer_path = None, 
                           answer_type = 'sentence', question_key = 'grasp-handle'):
        """Yields examples from the HDF5 file."""
        
        ## answer type is 'text'
        if question_path is not None:
            with open(question_path) as file:
                questions = json.load(file)
                question_template = questions[answer_type]
                 
        if answer_path is not None:
            with open(answer_path) as file:
                behavior_file = json.load(file)
                if 'grasp' in question_key:
                    behavior_template = behavior_file['open-word-fork-grasp']
                elif 'place' in question_key:
                    behavior_template = behavior_file['open-word-fork-place']
                else:
                    raise ValueError(f"Invalid question key: {question_key}")
                for id in range(20):
                    
                    question = question_template[question_key]

                    if question_key == 'grasp-handle':
                        modes = np.random.choice([0,1,2], 6)
                        while 0 not in modes:
                            modes = np.random.choice([0,1,2], 6)
                    elif question_key == 'grasp-tines':
                        modes = np.random.choice([0,1,2], 6)
                        while 1 not in modes:
                            modes = np.random.choice([0,1,2], 6)
                    elif question_key == 'place-bowl':
                        modes = np.random.choice([0,1], 6)
                        while 0 not in modes:
                            modes = np.random.choice([0,1], 6)
                    else:
                        raise ValueError(f"Invalid question key: {question_key}")

                    for i in range(6):
                        question = question.replace(f'BEHAVIOR_MODE{i+1}', random.choice(behavior_template[str(modes[i])]))
                    # Generate the answer
                    if question_key == 'grasp-handle':
                        answer = np.where(modes == 0)[0] + 1
                    elif question_key == 'grasp-tines':
                        answer = np.where(modes == 1)[0] + 1
                    elif question_key == 'place-bowl':
                        answer = np.where(modes == 0)[0] + 1
                    else:
                        raise ValueError(f"Invalid question key: {question_key}")
                    yield f"{id}", {
                        'question': question,
                        'answer': answer,
                    }


class RealDatacollector:
    def __init__(self, processor, data_config=None):
        self.processor = processor
        self.processor.tokenizer.padding_side = "right" # during training, one always uses padding on the right
        self.num_images = 0
        
    def __call__(self, samples):
        dialog = []
        for example in samples:

            current_dialog = [{"role":"assistant","content":[{"type": "text", "text": example['answer'].strip()}]}]
         
            current_dialog[0]["content"].append({"type": "text", "text": example['question'].strip()})
            dialog.append(current_dialog)

        batch = tokenize_dialogs(dialog, processor = self.processor)
        return batch

class RealDataEvalcollector:
    def __init__(self, processor, data_config=None):
        self.processor = processor
        self.processor.tokenizer.padding_side = "right" # during training, one always uses padding on the right
        self.num_images = 0
        
    def __call__(self, samples):
        dialog = []
        answers = []
        for example in samples:
      
            current_dialog = [ {"role":"user","content":[]},]

            current_dialog[0]["content"].append({"type": "text", "text": example['question'].strip()})
            dialog.append(current_dialog)
            answers.append(example['answer'].strip())
        batch = tokenize_dialogs(dialog, processor = self.processor, labels = answers)
        return batch
     
def get_custom_dataset(dataset_config, tokenizer, split, split_ratio=0.9):
    # load_dataset will return DatasetDict that contains all the data in the train set
    
    dataset = load_dataset(
            dataset_config.file,
            data_files={
                split: os.path.join(dataset_config.data_path, f'{split}.hdf5'), 
            },
            trust_remote_code=True,
            answer_type = dataset_config.answer_type,
            question_key = dataset_config.question_key,
        )
    return dataset[split]
    
def get_data_collator(processor, data_config=None):
    return RealDatacollector(processor, data_config)

def get_eval_data_collator(processor, data_config=None):
    return RealDataEvalcollector(processor, data_config)