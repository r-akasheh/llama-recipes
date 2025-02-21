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





# def compute_metrics(eval_pred):
#     """
#     Compute evaluation metrics for VQA generation task.

#     Args:
#         eval_pred: A tuple containing (predictions, labels)
#             - predictions: Generated token IDs from the model
#             - labels: True token IDs

#     Returns:
#         A dictionary with metric names as keys and metric values as values.
#     """
#     decoded_preds, decoded_labels= eval_pred


#     # Convert to lowercase for case-insensitive comparison
#     decoded_preds = [pred.lower() for pred in decoded_preds]
#     decoded_labels = [label.lower() for label in decoded_labels]

#     # Calculate accuracy: exact match
#     accuracy = accuracy_score(decoded_labels, decoded_preds)

#     # For binary metrics, map to binary labels
#     label_mapping = {"failure": 0, "success": 1}
#     binary_preds = [label_mapping.get(pred, -1) for pred in decoded_preds]
#     binary_labels = [label_mapping.get(label, -1) for label in decoded_labels]

#     # Remove instances where prediction is invalid (-1)
#     valid_indices = [i for i, pred in enumerate(binary_preds) if pred != -1]
#     binary_preds = [binary_preds[i] for i in valid_indices]
#     binary_labels = [binary_labels[i] for i in valid_indices]

#     precision, recall, f1, _ = precision_recall_fscore_support(
#         binary_labels, binary_preds, average='binary', pos_label=1
#     )

#     return {
#         'accuracy': accuracy,
#         'precision': precision,
#         'recall': recall,
#         'f1': f1,
#     }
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
    batch["labels"] = torch.tensor(label_list) #torch.tensor(label_list)
    return batch

class HDF5VQADataset(datasets.GeneratorBasedBuilder):
    """Custom Dataset for VQA-like tasks from HDF5 files."""
    VERSION = datasets.Version(f"1.0.{int(time.time())}")

    def __init__(self, answer_type, *args, **kwargs):
        
        # self.num_images = num_images
        # self.latent_mode = latent_mode
        # self.imagined_steps = imagined_steps
        # self.num_history_images = num_history_images
        self.answer_type = answer_type
        # self.stride_size = stride_size
        # self.start_index = start_index
        super().__init__(*args, **kwargs)
      
        

    def _info(self):
        # steps = self.num_history_images - self.imagined_steps
        return datasets.DatasetInfo(
            description="A VQA-like dataset constructed from HDF5 files containing robot trajectories.",
            features=datasets.Features({
                # 'images_bytes': datasets.Sequence(datasets.Value("binary")),#datasets.Sequence(datasets.Image()),  # Sequence of images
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
        # failure_analysis_path = os.path.join("/".join(path),'failure_analysis.json')
        # self.index = 0
        if 'train' in data_files:
            keyword = 'train'
        else: 
            keyword = 'test'
        # failure_analysis_path = os.path.join("/".join(path),f'{keyword}_failure_analysis.json')
        return [
            SplitGenerator(
                name=keyword,
                gen_kwargs={"hdf5_paths": data_files[keyword],
                            "question_path": question_path,
                            'answer_path': answer_path,
                            # # 'failure_analysis_path': failure_analysis_path,
                            # 'stride_size': self.stride_size, 
                            'answer_type': self.answer_type,
                            # 'num_history_images': self.num_history_images,
                            # 'imagined_steps': self.imagined_steps,
                            # 'start_index': self.start_index
                            }
            )]



    def _generate_examples(self, hdf5_paths, question_path = None,  answer_path = None, 
                        #    failure_analysis_path = None, 
                           answer_type = 'sentence'):
        """Yields examples from the HDF5 file."""
        
        ## answer type is 'text'
        if question_path is not None:
            with open(question_path) as file:
                questions = json.load(file)
                question_template = questions[answer_type]
                # print('question_template:',question_template)   
        if answer_path is not None:
            with open(answer_path) as file:
                behavior_file = json.load(file)
                behavior_template = behavior_file['open-word']
                for id in range(15):
                    # if id < 10:
                    #     question_key = list(question_template.keys())[0]
                    # else: 
                    #     question_key = list(question_template.keys())[1]
                    question_key = "handle-new" #'interior-failure-monitoring' #'handle-failure-monitoring'
                        
                        # question_key = random.choice(list(question_template.keys()))
                    question = question_template[question_key]

                    # Determine behaviors and bad behaviors based on the selected key
                    # behaviors, bad_behaviors = (
                    #     (behavior_template[str(0)], behavior_template[str(np.random.choice([1, 2]))]) 
                    #     if question_key == 'handle' 
                    #     else (behavior_template[str(1)], behavior_template[str(np.random.choice([0, 2]))])
                    #     # behavior_template[str(np.random.choice([0,1,2]))], behavior_template[str(np.random.choice([0,1,2]))]
                    # )
                    modes = np.random.choice([0,1,2],6)
                    # if id < 5:
                    #     modes = [0]*6
                    # elif id < 10:
                    #     modes = [1]*6
                    # else: 
                    #     modes = [2]*6

                    # Ensure behavior templates are not empty
                    # if not behaviors or not bad_behaviors:
                    #     raise ValueError("Behavior templates cannot be empty.")

                    # Randomly select one behavior from each group
                    # modes = [random.choice(behaviors), random.choice(bad_behaviors)]
                    # random.shuffle(modes)  # Shuffle the order of modes

                    # Substitute placeholders in the question
                    # question = question.replace('BEHAVIOR_MODE1', modes[0]).replace('BEHAVIOR_MODE2', modes[1])
                    for i in range(6):
                        question = question.replace(f'BEHAVIOR_MODE{i+1}', random.choice(behavior_template[str(modes[i])]))
                    # Generate the answer
                    answer = f"Strategy: {modes[0]}"
                    yield f"{id}", {
                        'question': question,
                        'answer': answer,
                    }
                    # print('Time taken for yield :', time.time() - start_time)   


class RealDatacollector:
    def __init__(self, processor, data_config=None):
        self.processor = processor
        self.processor.tokenizer.padding_side = "right" # during training, one always uses padding on the right
        self.num_images = 0
        
    def __call__(self, samples):
        dialog = []
        for example in samples:
            # length = len(example['images'])
            current_dialog = [{"role":"assistant","content":[{"type": "text", "text": example['answer'].strip()}]}]
         
            current_dialog[0]["content"].append({"type": "text", "text": example['question'].strip()})
            dialog.append(current_dialog)
        # breakpoint()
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
            # length = len(example['images'])            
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
                split: os.path.join(dataset_config.data_path, f'{split}_relabel.hdf5'), ## cup_35_5.hdf5
            },
            trust_remote_code=True,
            answer_type = dataset_config.answer_type,
            # latent_mode = dataset_config.latent_mode,
            # num_images = dataset_config.num_images,
            # imagined_steps = dataset_config.imagined_steps,
            # num_history_images = dataset_config.num_history_images,
            # stride_size = dataset_config.stride_size,
            # start_index = dataset_config.start_index,
        )
    dataset.save_to_disk(f'/data/cup_dataset_1_history/{split}')
    # dataset = dataset.map(decode_images, batched=False, remove_columns=["images_bytes"], num_proc=10)
    return dataset[split]
    
    
   
    
def get_data_collator(processor, data_config=None):
    # return lambda x: process(x, processor)
    return RealDatacollector(processor, data_config)

def get_eval_data_collator(processor, data_config=None):
    return RealDataEvalcollector(processor, data_config)