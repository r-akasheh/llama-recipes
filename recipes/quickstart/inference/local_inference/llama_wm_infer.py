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
import argparse
accelerator = Accelerator()
from robomimic.config import Config
device = accelerator.device

# Constants
DEFAULT_MODEL = "meta-llama/Llama-3.2-11B-Vision-Instruct/custom"

def process_config(task_name = 'GraspCup'):
    yaml.YAML(typ="safe", pure=True)
    if 'Cup' in task_name:
        configs = yaml.load((Path(dreamer.__file__).parent/'../../configs/wm_cup_config.yaml').read_text())
    elif 'Bag' in task_name:
        configs = yaml.load((Path(dreamer.__file__).parent/'../../configs/wm_bag_config.yaml').read_text())
    elif 'Fork' in task_name:
        configs = yaml.load((Path(dreamer.__file__).parent/'../../configs/wm_fork_config.yaml').read_text())
    else: 
        raise ValueError('task name not recognized')
    # configs = yaml.load((Path(dreamer.__file__).parent/'../../configs/wm_cup_config.yaml').read_text())
    # final_config = Config(configs['defaults'])
    return configs

def load_model_and_processor(model_name: str, peft_model: str = None, task_name: str = 'GraspCup'):
    """
    Load the model and processor based on the 11B or 90B model.
    """
    if model_name is None:
        model_name = DEFAULT_MODEL
    config = MllamaConfig.from_pretrained(model_name)
    wm_configs = process_config(task_name)
    # edit_config = MllamaWMConfig(config, wm_configs)
    config.wm_config = wm_configs
    # config.vision_config['vision_output_dim'] = 512
    # kwargs = dict(vision_output_dim=512)
    # update_config((config.vision_config,), **kwargs)
   
    model = MllamaForConditionalGenerationWM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            config = config,
            use_safetensors=True,
            device_map=device,
        )
    
    # model.save_pretrained('mllama/Llama-3.2-11B-Vision-Instruct/custom_keep_projection', push_to_hub=False)
 
    # model.embed_output_dim = wm_configs['defaults']['dyn_deter'] + wm_configs['defaults']['dyn_stoch']

    # model.remove_vision_model()
    if peft_model is not None:
        model = load_peft_model(model, peft_model)
 
    processor = MllamaWMProcessor.from_pretrained(model_name, device_map = device,  use_safetensors=True)

    processor.image_processor = MllamaWMImageProcessor.from_pretrained(model_name,device_map = device, use_safetensors=True, 
                                                                       config = config.wm_config ,new_type='MllamaWMImageProcessor')
    # processor.save_pretrained('mllama/Llama-3.2-11B-Vision-Instruct/custom_keep_projection', push_to_hub=False)
    # processor.image_processor.save_pretrained('meta-llama/Llama-3.2-11B-Vision-Instruct/custom', push_to_hub=False)
    model, processor = accelerator.prepare(model, processor)
    # model.wm_model = model.wm_model.to(torch.float32)
    model.initialize_vision_model()
    model.wm_model = model.wm_model.to(device)
    return model, processor

def calculate_metrics(predicted, ground_truth):
    """
    Calculate Exact Match, Precision, Recall, F1 Score, and Jaccard Similarity
    given two lists as input.

    Args:
        predicted (list): List of predicted labels
        ground_truth (list): List of ground truth labels

    Returns:
        dict: A dictionary containing all calculated metrics
    """
    # Convert lists to sets for easier comparison
    predicted_set = set(predicted)
    ground_truth_set = set(ground_truth)

    # Exact Match
    exact_match = 1 if predicted_set == ground_truth_set else 0

    # Precision (Avoiding division by zero)
    true_positives = len(predicted_set & ground_truth_set)
    false_positives = len(predicted_set - ground_truth_set)
    false_negatives = len(ground_truth_set - predicted_set)

    if (true_positives + false_positives) > 0:
        precision = true_positives / (true_positives + false_positives)
    else:
        precision = 0

    # Recall (Avoiding division by zero)
    if (true_positives + false_negatives) > 0:
        recall = true_positives / (true_positives + false_negatives)
    else:
        recall = 0

    # F1 Score (Avoiding division by zero)
    if (precision + recall) > 0:
        f1_score = (2 * precision * recall) / (precision + recall)
    else:
        f1_score = 0

    # Jaccard Similarity (Avoiding division by zero)
    if len(predicted_set | ground_truth_set) > 0:
        jaccard_similarity = len(predicted_set & ground_truth_set) / len(predicted_set | ground_truth_set)
    else:
        jaccard_similarity = 0

    # Return results as a dictionary
    return {
        "Exact Match": exact_match,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1_score,
        "Jaccard Similarity": jaccard_similarity
    }

def generate_text_from_image(
    model, processor, batch, temperature: float, top_p: float, use_sentence = False
):
    """
    Generate text from an image using the model and processor.
    """
    inputs = batch.to(device)
    temperature = 0.0
    # top_p = 0.9
    start_time = time.time()
    outputs = model.generate(
        **inputs, 
        # temperature = 0.01,
        # temperature = 0.1,
        # temperature = temperature, 
        # temperature = 2.0,
        # top_p = 0.9,
        # temperature = 0.01,
        # temperature = 0.01,
        # temperature = 0.5, ## other 0.01
        max_new_tokens=850#30 #512
    )
    print("the inference time is", time.time() - start_time)
    #  Clean up the output to remove system tokens
    ## check where  <|start_header_id|>assistant<|end_header_id|> first occur in the string output
    labels = batch['labels']

    print('ground_truth labels', labels)
    import numpy as np
    ground_truth_labels = []
    for label in labels:
        # label = np.array([x for x in label if x != -100 and x!=128009])
        # print(label)
        # decode_label = processor.decode(label)
        ground_truth_labels.append(label.lower())
    start_header_id = "<|start_header_id|>assistant<|end_header_id|>"
    end_header_id = "<|eot_id|>"
    ## check if the start_header_id is in the output
    input_start_header_id = "<|start_header_id|>user<|end_header_id|>"
    
    ## save prediction as a list
    predictions = []
    
    for i,output in enumerate(outputs):
        print('---------------------------------')
        # print('output', output)
        raw_output = processor.decode(output)
        raw_input = processor.decode(inputs['input_ids'][i])
        if input_start_header_id in raw_input:
            start_index = raw_input.find(input_start_header_id)
            assistant_input = raw_input[start_index + len(input_start_header_id):].strip()
            end_index = assistant_input.find(end_header_id)
            assistant_input = assistant_input[:end_index].strip().lower()
            # assistant_input = assistant_input.replace(".", "")
            # print('Assistant Input:    ', assistant_input)
        if start_header_id in raw_output:
            start_index = raw_output.find(start_header_id)
            assistant_output = raw_output[start_index + len(start_header_id):].strip()
            end_index = assistant_output.find(end_header_id)
            cleaned_output = assistant_output[:end_index].strip().lower()
            cleaned_output = cleaned_output.replace(".", "")
            if use_sentence:
                 print('cleaned_output', cleaned_output)
            # if "failure" in cleaned_output:
            #     cleaned_output = "failure"
            # elif "success" in cleaned_output:
            #     cleaned_output = "success"
            # else:
            #     cleaned_output = "none"
                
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
# def task_specific_metric(text):
#     keywords = {
#         0: ["handle", "grasp handle", "by the handle"],
#         1: ["inside", "interior", "inner", "rim", "by the rim", "within"],
#         2: ["fail", "unable", "struggle", "did not", "could not", "does not", "unsuccessful", "trouble", "not succeed", "not manage"]
#     }
#     for label, terms in keywords.items():
#         if any(term in text.lower() for term in terms):
#             return label
#     return 3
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
    # if 'bag' in dataset_config.data_path:
    #     task_name = 'GraspBag'
    # elif 'cup' in dataset_config.data_path:
    #     task_name = 'GraspCup'
    if 'cup' in dataset_config.data_path:
        task_name = 'GraspCup'
    elif 'bag' in dataset_config.data_path:
        task_name = 'GraspBag'
    elif 'fork' in dataset_config.data_path:
        task_name = 'GraspFork'
    if 'peft_model_name' in kwargs:
        
        model, processor = load_model_and_processor(kwargs['model_name'],kwargs['peft_model_name'], task_name)
    else: 
        model, processor = load_model_and_processor(kwargs['model_name'], task_name=task_name)
    model.init_dataset_config(dataset_config)
    processor.init_dataset_config(dataset_config)
    dataset = get_preprocessed_dataset(processor, dataset_config, split=dataset_config.test_split)
    val_dl_kwargs = get_dataloader_kwargs(
        train_config, dataset, processor, dataset_config.test_split
    )
    print("length of dataset_train", len(dataset))
    # custom_data_collator = get_custom_data_collator(processor, dataset_config)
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
        label, prediction = generate_text_from_image(model, processor, batch, kwargs['temperature'], kwargs['top_p'], kwargs['use_sentence'])
        labels.extend(label)
        predictions.extend(prediction)
    
    ## compute the matrix, precision, recall, fpr, npr
    ## the labels are success or failure, the predictions are success or failure
    # print('labels', labels) 
    # print('predictions', predictions)
    # if kwargs['use_sentence']:
    #     labels_num = torch.tensor([1 if 'normal' in label or 'success' in label else 0 for label in labels])
    #     predictions_num = torch.tensor([1 if 'normal' in label  or 'success' in prediction else 0 for prediction in predictions])

    # else:
    #     labels_num = torch.tensor([1 if label == 'success' else 0 for label in labels])
    #     predictions_num = torch.tensor([1 if prediction == 'success' else 0 for prediction in predictions])
    label_nums = []
    prediction_nums = []
   
    if dataset_config.answer_type == 'snippet':
        
        labels_num = torch.tensor([1 if 'success' in label else  0 for label in labels])
        predictions_num = torch.tensor([1 if 'success' in prediction else 0 for prediction in predictions])
        class_acc, matrix = confusion_matrix(labels_num, predictions_num, 2)
        print('labels', labels_num)
        print('predictions', predictions_num)
        results = {"class_acc_fail": class_acc[0], 'class_acc_success': class_acc[1],
                    'class_acc_fnr':matrix[1,0], 'class_acc_fpr':matrix[0,1]}
        overall_acc = (labels_num == predictions_num).sum() / labels_num.size(0)
    elif dataset_config.answer_type == 'category':
        results_table = {}
        for i, label in enumerate(labels):
            label_list = json.loads(label)
            pred_list = json.loads(predictions[i])
            results = calculate_metrics(label_list, pred_list)
            for key in results:
                if key not in results_table:
                    results_table[key] = []
                results_table[key].append(results[key])
        for key in results_table:
            results_table[key] = sum(results_table[key]) / len(results_table[key])
        print(results_table)
        overall_acc = results_table['Exact Match']
        results = results_table
        print('overall_acc', overall_acc)
    elif dataset_config.answer_type == 'snippet-binary':
        labels_num =  torch.tensor([1 if '1' in label else 0 for label in labels])

        predictions_num = torch.tensor([1 if '1' in prediction else 0 for prediction in predictions])
        print('labels', labels_num)
        print('predictions', predictions_num)
        class_acc, matrix = confusion_matrix(labels_num, predictions_num, 2)
        results = {"class_failure": class_acc[0], 'class_success': class_acc[1],
                   "matrix": matrix}
        overall_acc = (labels_num == predictions_num).sum() / labels_num.size(0)
    elif dataset_config.answer_type == 'behavior':
        ## map handle to 0, rim to 1, failure to 2
        # task_name = 'GraspCup' if 'cup' in dataset_config.data_path elif 'GraspBag'
        
        if task_name == 'GraspCup': 
            
            labels_num = torch.tensor([0 if 'handle' in label else 1 if 'interior' in label else 2 for label in labels])
            predictions_num = torch.tensor([0 if 'handle' in prediction else 1 if 'interior' in prediction else 2 for prediction in predictions])
        elif task_name == 'GraspBag':
            labels_num = torch.tensor([0 if 'edge' in label else 1 if 'middle' in label else 2 for label in labels])
            predictions_num = torch.tensor([0 if 'edge' in prediction else 1 if 'middle' in prediction else 2 for prediction in predictions])
        elif task_name == 'GraspFork':
            labels_num = torch.tensor([0 if 'handle' in label else 1 if 'tines' in label or 'prong' in label else 2 for label in labels])
            predictions_num = torch.tensor([0 if 'handle' in prediction else 1 if 'tines' in prediction or 'prong' in prediction else 2 for prediction in predictions])
        print('labels', labels_num)
        print('predictions', predictions_num)
        class_acc, matrix = confusion_matrix(labels_num, predictions_num, 3)
        results = {"class_handle": class_acc[0], 'class_rim': class_acc[1], 'class_failure': class_acc[2],
                   "matrix": matrix}
        overall_acc = (labels_num == predictions_num).sum() / labels_num.size(0)
    elif dataset_config.answer_type == "open-word-fork" or dataset_config.answer_type == "open-word":
        # task_name = 'GraspCup' if 'cup' in dataset_config.data_path else 'GraspBag'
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
        print('labels', labels_nums)
        print('predictions', prediction_nums)
        ## compute this for the first 30 and last 30 separately
        for i in range(2):
            class_acc, matrix = confusion_matrix(labels_nums[30 * i:30* (i+1)], prediction_nums[30 * i:30* (i+1)], 4)
            results = {"class_handle": class_acc[0], 'class_rim': class_acc[1], 'class_failure': class_acc[2],
                    'class_unknown': class_acc[3], "matrix": matrix}
            overall_acc = (labels_nums[30 * i:30* (i+1)] == prediction_nums[30 * i:30* (i+1)]).sum() / labels_nums[30 * i:30* (i+1)].size(0)
            print('results', results)
            print('overall_acc', overall_acc)
    else: 
        class_acc, matrix = confusion_matrix(labels_num, predictions_num, 2)
        results = {"class_acc_fail": class_acc[0], 'class_acc_success': class_acc[1], 
                    'class_acc_fnr':matrix[1,0], 'class_acc_fpr':matrix[0,1]}
        overall_acc = (labels_num == predictions_num).sum() / labels_num.size(0)
    print("results", results)
    print('overall_acc', overall_acc)   
    ## dump every thing into a json file
    results_dict = {}
    results_dict['results'] = results
    results_dict['overall_acc'] = overall_acc.numpy()
    results_dict['labels'] = labels
    results_dict['predictions'] = predictions
    results_dict['labels_num'] = labels_nums.numpy()
    results_dict['predictions_num'] = prediction_nums.numpy()
    path_name = 'fork_task_results/llama_test.pkl'
    if os.path.exists(path_name):
       raise ValueError(f"{path_name} already exists")
    with open(path_name, 'wb') as f:
        pickle.dump(results_dict, f)


if __name__ == "__main__":
    # parser = argparse.ArgumentParser(
    #     description="Generate text from an image and prompt using the 3.2 MM Llama model."
    # )
    # parser.add_argument("--image_path", type=str, help="Path to the image file")
    # parser.add_argument(
    #     "--prompt_text", type=str, help="Prompt text to describe the image"
    # )
    # parser.add_argument(
    #     "--temperature",
    #     type=float,
    #     default=0.7,
    #     help="Temperature for generation (default: 0.7)",
    # )
    # parser.add_argument(
    #     "--top_p", type=float, default=0.9, help="Top p for generation (default: 0.9)"
    # )
    # parser.add_argument(
    #     "--model_name",
    #     type=str,
    #     default=DEFAULT_MODEL,
    #     help=f"Model name (default: '{DEFAULT_MODEL}')",
    # )
    # parser.add_argument(
    #     "--perf_model_name",
    #     type=str,
    #     default = None,
    #     help="Model name for performance testing",
    # )
    # args = parser.parse_args()
    # main(
        # args.image_path, args.prompt_text, args.temperature, args.top_p, args.model_name
    # )
    # mp.set_start_method("spawn")
    # wandb.init(project='llama_recipes')
    
    fire.Fire(main)
