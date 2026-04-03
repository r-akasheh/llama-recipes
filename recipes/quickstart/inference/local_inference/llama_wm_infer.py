import argparse
import os
import sys
import wandb
import torch
from accelerate import Accelerator
from PIL import Image as PIL_Image
# from transformers import MllamaForConditionalGeneration, MllamaProcessor
from llama_recipes.models.mllama_model import MllamaForConditionalGenerationWM, MllamaWMProcessor, MllamaWMImageProcessor, MllamaWMConfig
from llama_recipes.models.mllama_model import MllamaConfig
from llama_recipes.utils.dataset_utils import (
    get_custom_data_collator,
    get_custom_eval_data_collator,
    get_preprocessed_dataset,
)
from llama_recipes.utils.config_utils import generate_dataset_config, update_config,get_dataloader_kwargs
from llama_recipes.inference.model_utils import load_model, load_peft_model
from transformers.configuration_utils import PretrainedConfig
from llama_recipes.configs import (
    fsdp_config as FSDP_CONFIG,
    # quantization_config as QUANTIZATION_CONFIG,
    train_config as TRAIN_CONFIG,
)
from llama_recipes.utils.train_utils import task_specific_metric
import json
import pickle
import torch.multiprocessing as mp
import yaml
from pathlib import Path
import fire
import dreamer.dreamer
from dreamer import tools
import ruamel.yaml as yaml
import time
import re
import argparse
accelerator = Accelerator()
from robomimic.config import Config
device = accelerator.device

# Constants
DEFAULT_MODEL = "meta-llama/Llama-3.2-11B-Vision-Instruct/custom"

def process_config(task_name='GraspCup', wm_config_path=None):
    yaml.YAML(typ="safe", pure=True)
    if wm_config_path is not None:
        return yaml.load(Path(wm_config_path).read_text())
    if 'Cup' in task_name:
        configs = yaml.load((Path(dreamer.__file__).parent / '../../configs/wm_cup_config.yaml').read_text())
    elif 'Bag' in task_name:
        configs = yaml.load((Path(dreamer.__file__).parent / '../../configs/wm_bag_config.yaml').read_text())
    elif 'Fork' in task_name:
        configs = yaml.load((Path(dreamer.__file__).parent / '../../configs/wm_fork_config.yaml').read_text())
    else:
        raise ValueError(
            f"Could not infer WM config from task_name='{task_name}'. "
            "Provide --wm_config_path /absolute/path/to/wm_config.yaml"
        )
    return configs

def load_model_and_processor(model_name: str, peft_model: str = None, task_name: str = 'GraspCup', wm_config_path: str = None):
    """
    Load the model and processor based on the 11B or 90B model.
    """
    if model_name is None:
        model_name = DEFAULT_MODEL
    config = MllamaConfig.from_pretrained(model_name)
    wm_configs = process_config(task_name, wm_config_path=wm_config_path)
    config.wm_config = wm_configs
   
    model = MllamaForConditionalGenerationWM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            config = config,
            use_safetensors=True,
            device_map=device,
        )
    
    if peft_model is not None:
        model = load_peft_model(model, peft_model)
 
    processor = MllamaWMProcessor.from_pretrained(model_name, device_map = device,  use_safetensors=True)

    processor.image_processor = MllamaWMImageProcessor.from_pretrained(model_name,device_map = device, use_safetensors=True, 
                                                                       config = config.wm_config ,new_type='MllamaWMImageProcessor')
    model, processor = accelerator.prepare(model, processor)
    model.initialize_vision_model()
    model.wm_model = model.wm_model.to(device)
    return model, processor



def generate_text_from_image(
    model, processor, batch, use_sentence = False, temperature = None, max_new_tokens = 50
):
    """
    Generate text from an image using the model and processor.
    """
    inputs = batch.to(device)
    start_time = time.time()
    if temperature is not None:
        outputs = model.generate(
            **inputs, 
            temperature = temperature,
            max_new_tokens=max_new_tokens #850#30 #512
        )
    else:
        outputs = model.generate(
            **inputs, 
            max_new_tokens=max_new_tokens #850#30 #512
        )
    print("the inference time is", time.time() - start_time)
    #  Clean up the output to remove system tokens
    ## check where  <|start_header_id|>assistant<|end_header_id|> first occur in the string output
    labels = batch['labels']

    print('ground_truth labels', labels)
    import numpy as np
    ground_truth_labels = []
    for label in labels:
        ground_truth_labels.append(label.lower())
    start_header_id = "<|start_header_id|>assistant<|end_header_id|>"
    end_header_id = "<|eot_id|>"
    ## check if the start_header_id is in the output
    input_start_header_id = "<|start_header_id|>user<|end_header_id|>"
    
    ## save prediction as a list
    predictions = []
    
    for i,output in enumerate(outputs):
        print('---------------------------------')
        raw_output = processor.decode(output)
        raw_input = processor.decode(inputs['input_ids'][i])
        if input_start_header_id in raw_input:
            start_index = raw_input.find(input_start_header_id)
            assistant_input = raw_input[start_index + len(input_start_header_id):].strip()
            end_index = assistant_input.find(end_header_id)
            assistant_input = assistant_input[:end_index].strip().lower()
        if start_header_id in raw_output:
            start_index = raw_output.find(start_header_id)
            assistant_output = raw_output[start_index + len(start_header_id):].strip()
            end_index = assistant_output.find(end_header_id)
            cleaned_output = assistant_output[:end_index].strip().lower()
            cleaned_output = cleaned_output.replace(".", "")
            if use_sentence:
                 print('cleaned_output', cleaned_output)
                
        predictions.append(cleaned_output)
    return ground_truth_labels, predictions

def confusion_matrix(y_true, y_pred, num_classes):
        conf_matrix = torch.zeros(num_classes, num_classes, dtype=torch.int64)
        for t, p in zip(y_true.view(-1), y_pred.view(-1)):
            conf_matrix[t.long(), p.long()] += 1
        conf_matrix_norm = conf_matrix / conf_matrix.sum(axis=1, keepdims=True)
        conf_matrix_no_nan = torch.where(torch.isnan(conf_matrix_norm), torch.zeros_like(conf_matrix_norm), conf_matrix_norm)
        ## turn that into a numpy array
        return torch.diag(conf_matrix_no_nan).numpy(), conf_matrix_no_nan.numpy()

def main(
    **kwargs
    # image_path: str, prompt_text: str, temperature: float, top_p: float, model_name: str
):
    """
    Call all the functions.
    """
    ## get the eval dataset
    train_config, fsdp_config = TRAIN_CONFIG(), FSDP_CONFIG()
    update_config((train_config, fsdp_config), **kwargs)
    dataset_config = generate_dataset_config(train_config, kwargs)
    wm_config_path = kwargs.get('wm_config_path', None)
    task_name = None
    if 'cup' in dataset_config.data_path.lower():
        task_name = 'GraspCup'
    elif 'bag' in dataset_config.data_path.lower():
        task_name = 'GraspBag'
    elif 'fork' in dataset_config.data_path.lower():
        task_name = 'GraspFork'
    elif wm_config_path is None:
        raise ValueError(
            "Could not infer task from dataset path. "
            "Please pass --wm_config_path for custom datasets."
        )

    if 'peft_model_name' in kwargs:
        model, processor = load_model_and_processor(
            kwargs['model_name'],
            kwargs['peft_model_name'],
            task_name or 'Custom',
            wm_config_path=wm_config_path,
        )
    else:
        model, processor = load_model_and_processor(
            kwargs['model_name'],
            task_name=task_name or 'Custom',
            wm_config_path=wm_config_path,
        )
    model.init_dataset_config(dataset_config)
    processor.init_dataset_config(dataset_config)
    dataset = get_preprocessed_dataset(processor, dataset_config, split=dataset_config.test_split)
    val_dl_kwargs = get_dataloader_kwargs(
        train_config, dataset, processor, dataset_config.test_split
    )
    print("length of dataset_train", len(dataset))
 
    custom_data_collator = get_custom_eval_data_collator(processor, dataset_config)
    if custom_data_collator:
        print("custom_data_collator is used")
        val_dl_kwargs["collate_fn"] = custom_data_collator
        
    eval_dataloader = torch.utils.data.DataLoader(
            dataset,
            num_workers=train_config.num_workers_dataloader,
            pin_memory=True,
            **val_dl_kwargs,
        )
    labels = []
    predictions = []
    for batch in eval_dataloader:
        if 'temperature' in kwargs.keys():
            temperature = kwargs['temperature']
        else:
            temperature = None
        if dataset_config.answer_type == 'text':
            max_new_tokens = 850
        else:
            max_new_tokens = 50
        label, prediction = generate_text_from_image(model, processor, batch, kwargs['use_sentence'], temperature = temperature, max_new_tokens= max_new_tokens)
        labels.extend(label)
        predictions.extend(prediction)
    
    label_nums = []
    prediction_nums = []
   

    if 'text' in dataset_config.answer_type:
        correct_predictions = 0
        for i, prediction in enumerate(predictions):
            ## finding 0-9 in the sentnece to extract the mode number
            match = re.search(r'\b\d+\b', prediction)
            if match:
                prediction_num = int(match.group())
                if str(prediction_num) in labels[i]:
                    print('prediction', prediction)
                    print('label', labels[i])
                    correct_predictions += 1
        overall_acc = correct_predictions / len(predictions)
        print('overall_acc', overall_acc)
        
    else:
        for label in labels:
            label_num = task_specific_metric(label, task_name=task_name)
            if label_num == 3:
                print('label', label)
            label_nums.append(label_num)
        for prediction in predictions:
            prediction_num = task_specific_metric(prediction, task_name=task_name)
            if prediction_num == 3:
                print('prediction', prediction)
            prediction_nums.append(prediction_num)
        labels_nums = torch.tensor(label_nums)
        prediction_nums = torch.tensor(prediction_nums)
        ## whether to print the labels and predictions
        if kwargs['print_labels_predictions']:
            print('labels', labels_nums)
            print('predictions', prediction_nums)
        ## compute this for the first 30 and last 30 separately
        if 'fork' in dataset_config.data_path:
            ## for fork , there are 2 phases, 
            ## 1) pick, a) pick the handle, b) pick the tines, c) failure
            ## 2) place, a) place in the bowl, b) place outside the bowl
            num_phases = 2
        else:
            num_phases = 1
        for i in range(num_phases):
            dim = prediction_nums.max() - prediction_nums.min() + 1
            class_acc, matrix = confusion_matrix(labels_nums[30 * i:30* (i+1)], prediction_nums[30 * i:30* (i+1)], dim)
            results = {"class_first_behavior": class_acc[0], 'class_second_behavior': class_acc[1], 'class_failure': class_acc[2],
                    'class_unknown': class_acc[3], "matrix": matrix}
            overall_acc = (labels_nums[30 * i:30* (i+1)] == prediction_nums[30 * i:30* (i+1)]).sum() / labels_nums[30 * i:30* (i+1)].size(0)
            print(f'Phase {i+1} results:')
            print('results', results)
            print('overall_acc', overall_acc)
   
 



if __name__ == "__main__":
  
    fire.Fire(main)
