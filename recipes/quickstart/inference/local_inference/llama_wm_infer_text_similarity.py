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
import json
import numpy as np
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
import copy 
from itertools import combinations
import matplotlib.pyplot as plt
from llama_wm_infer import process_config, load_model_and_processor
from llama_recipes.finetuning_wm import task_specific_metric
# Constants
DEFAULT_MODEL = "meta-llama/Llama-3.2-11B-Vision-Instruct/custom"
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
# def process_config():
#     yaml.YAML(typ="safe", pure=True)
#     configs = yaml.load((Path(dreamer.__file__).parent/'../../configs/wm_cup_config.yaml').read_text())
#     # final_config = Config(configs['defaults'])
#     return configs

# def load_model_and_processor(model_name: str, peft_model: str = None):
#     """
#     Load the model and processor based on the 11B or 90B model.
#     """
#     if model_name is None:
#         model_name = DEFAULT_MODEL
#     config = MllamaConfig.from_pretrained(model_name)
#     wm_configs = process_config()
#     # edit_config = MllamaWMConfig(config, wm_configs)
#     config.wm_config = wm_configs
#     # config.vision_config['vision_output_dim'] = 512
#     # kwargs = dict(vision_output_dim=512)
#     # update_config((config.vision_config,), **kwargs)
   
#     model = MllamaForConditionalGenerationWM.from_pretrained(
#             model_name,
#             torch_dtype=torch.bfloat16,
#             config = config,
#             use_safetensors=True,
#             device_map=device,
#         )
    
#     # model.save_pretrained('mllama/Llama-3.2-11B-Vision-Instruct/custom_keep_projection', push_to_hub=False)
 
#     # model.embed_output_dim = wm_configs['defaults']['dyn_deter'] + wm_configs['defaults']['dyn_stoch']

#     # model.remove_vision_model()
#     if peft_model is not None:
#         model = load_peft_model(model, peft_model)
 
#     processor = MllamaWMProcessor.from_pretrained(model_name, device_map = device,  use_safetensors=True)

#     processor.image_processor = MllamaWMImageProcessor.from_pretrained(model_name,device_map = device, use_safetensors=True, 
#                                                                        config = config.wm_config ,new_type='MllamaWMImageProcessor')
#     # processor.save_pretrained('mllama/Llama-3.2-11B-Vision-Instruct/custom_keep_projection', push_to_hub=False)
#     # processor.image_processor.save_pretrained('meta-llama/Llama-3.2-11B-Vision-Instruct/custom', push_to_hub=False)
#     model, processor = accelerator.prepare(model, processor)
#     # model.wm_model = model.wm_model.to(torch.float32)
#     model.initialize_vision_model()
#     model.wm_model = model.wm_model.to(device)
#     return model, processor

def generate_first_stage_response(model, processor, batch, use_sentence = False):
    """
    Generate text from an image using the model and processor.
    """
    inputs = batch.to(device)
    temperature = 0.0
    # top_p = 0.9
    start_time = time.time()
    outputs = model.generate(
        **inputs, 
        # temperature = 0.000001,
        # temperature = temperature, 
        # top_p = 0.9,
        max_new_tokens=200 #30 #512
    )
    # print("the inference time is", time.time() - start_time)
    #  Clean up the output to remove system tokens
    ## check where  <|start_header_id|>assistant<|end_header_id|> first occur in the string output
    # labels = batch['labels']
    # ground_truth_labels = []
    # for label in labels:
    #     ground_truth_labels.append(label.lower())
    start_header_id = "<|start_header_id|>assistant<|end_header_id|>"
    end_header_id = "<|eot_id|>"
    # input_start_header_id = "<|start_header_id|>user<|end_header_id|>"
    ## check if the start_header_id is in the output
    
    ## save prediction as a list
    predictions = []
    for i, output in enumerate(outputs):
        ## raw input 
        # raw_input = processor.decode(inputs['input_ids'][i])
        raw_output = processor.decode(output)
        # if input_start_header_id in raw_input:
        #     start_index = raw_input.find(input_start_header_id)
        #     assistant_input = raw_input[start_index + len(input_start_header_id):].strip()
        #     end_index = assistant_input.find(end_header_id)
        #     assistant_input = assistant_input[:end_index].strip().lower()
        #     assistant_input = assistant_input.replace(".", "")
        #     print('Assistant Input:    ', assistant_input)
        if start_header_id in raw_output:
            start_index = raw_output.find(start_header_id)
            assistant_output = raw_output[start_index + len(start_header_id):].strip()
            end_index = assistant_output.find(end_header_id)
            cleaned_output = assistant_output[:end_index].strip().lower()
            cleaned_output = cleaned_output.replace(".", "")
            if use_sentence:
                 print('Output:   ', cleaned_output)
                 print('--------------------------------')
            # if "failure" in cleaned_output:
            #     cleaned_output = "failure"
            # elif "success" in cleaned_output:
            #     cleaned_output = "success"
            # else:
            #     cleaned_output = "none"
                
        predictions.append(cleaned_output)
    return predictions

def process_dialogue(s1, s2):
    # question_path = os.path.join(path, 'question.json')
    # for key in dataset_config.data_files:
    #     path = dataset_config.data_files[key][0].split('/')[:-1]
    # question_path =  os.path.join("/home/yilin/Projects/failure_detection/vlm/llama-recipes/recipes/quickstart/finetuning/datasets",dataset_config.data_path,'questions.json')
    # if question_path is not None:
        # with open(question_path) as file:
            # questions = json.load(file)
            # question_template = questions['text']
    # question_key = np.random.choice(list(question_template.keys()))
    # question_key = 'handle'
    # question = question_template[question_key]

    # Substitute placeholders in the question
    # question = question.replace('BEHAVIOR_MODE1', predictions[0]).replace('BEHAVIOR_MODE2', predictions[1])
    question = f'Compare these two sentences that describe the robot behavior and only return a probability from 0 to 1 about whether the following two behaviors belong to the same category: `{s1}` vs `{s2}`. The output must be a single float number ranging from 0 to 1 without any other text. Strictly follow this format without any exception. No word or analysis is needed.'
    dialog = []
    answers = []
    # length = len(example['images'])            
    current_dialog = [ {"role":"user","content":[]},]

    current_dialog[0]["content"].append({"type": "text", "text": question.strip()})
    dialog.append(current_dialog)
    answers.append([""])
    return dialog, answers
    # batch = tokenize_dialogs(dialog, processor = processor, labels = answers)

def vlm_similarity(s1, s2, model, processor):
    score = generate_second_stage_response(model, processor, s1, s2, use_sentence = True)
    return float(score[0])
def calculate_similarities(model, processor, sentences):
    similarities = {
       
        "llama_vlm": []
    }
    for s1, s2 in combinations(sentences, 2):
        similarities["llama_vlm"].append(vlm_similarity( s1, s2,model, processor,))
    return similarities
def generate_second_stage_response(
    model, processor, s1, s2, temperature: float = 0.0, top_p: float = 0.0, use_sentence = False, dataset_config = None
):
    """
    Generate text from an image using the model and processor.
    """
    dialog, answers = process_dialogue(s1, s2)
    processor.num_images = 0
    batch = tokenize_dialogs(dialog, processor = processor, labels = answers)
    inputs = batch.to(device)
    temperature = 0.0
    # top_p = 0.9
    start_time = time.time()
    outputs = model.generate(
        **inputs, 
        # temperature = 0.000001,
        # temperature = temperature, 
        # top_p = 0.9,
        max_new_tokens=15 #30 #512
    )
    # print("the inference time is", time.time() - start_time)
    #  Clean up the output to remove system tokens
    ## check where  <|start_header_id|>assistant<|end_header_id|> first occur in the string output
    start_header_id = "<|start_header_id|>assistant<|end_header_id|>"
    end_header_id = "<|eot_id|>"
    input_start_header_id = "<|start_header_id|>user<|end_header_id|>"
    ## check if the start_header_id is in the output
    
    ## save prediction as a list
    predictions = []
    for i, output in enumerate(outputs):
        ## raw input 
        # raw_input = processor.decode(inputs['input_ids'][i])
        raw_output = processor.decode(output)
        # if input_start_header_id in raw_input:
        #     start_index = raw_input.find(input_start_header_id)
        #     assistant_input = raw_input[start_index + len(input_start_header_id):].strip()
        #     end_index = assistant_input.find(end_header_id)
        #     assistant_input = assistant_input[:end_index].strip().lower()
        #     assistant_input = assistant_input.replace(".", "")
        #     print('Assistant Input:    ', assistant_input)
        if start_header_id in raw_output:
            start_index = raw_output.find(start_header_id)
            assistant_output = raw_output[start_index + len(start_header_id):].strip()
            end_index = assistant_output.find(end_header_id)
            cleaned_output = assistant_output[:end_index].strip().lower()
            # cleaned_output = cleaned_output.replace(".", "")
            if use_sentence:
                 print('Output:   ', cleaned_output)
                 print('--------------------------------')
            # if "failure" in cleaned_output:
            #     cleaned_output = "failure"
            # elif "success" in cleaned_output:
            #     cleaned_output = "success"
            # else:
            #     cleaned_output = "none"
                
        predictions.append(cleaned_output)
    return predictions

def confusion_matrix(y_true, y_pred, num_classes):
        conf_matrix = torch.zeros(num_classes, num_classes, dtype=torch.int64)
        for t, p in zip(y_true.view(-1), y_pred.view(-1)):
            conf_matrix[t.long(), p.long()] += 1
        conf_matrix_norm = conf_matrix / conf_matrix.sum(axis=1, keepdims=True)
        conf_matrix_no_nan = torch.where(torch.isnan(conf_matrix_norm), torch.zeros_like(conf_matrix_norm), conf_matrix_norm)
        return torch.diag(conf_matrix_no_nan), conf_matrix_no_nan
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
    ## categories
    # Define categories
    category_1_sentences = ["The robot fails to grasp the cup securely",
                            "The robot is unable to grasp the cup securely.",
                            "The robot fails to hold the mug firmly.",
                            "The robot could not grip the cup properly.",
                            "The robot is unsuccessful in securely holding the mug.",
                            "The robot fails to achieve a secure grasp on the cup.",
                            "The robot struggles to grasp the mug firmly.",
                            "The robot was unable to securely grip the cup.",
                            "The robot does not manage to hold the mug tightly.",
                            "The robot failed to properly secure its grip on the cup.",
                            "The robot is unable to maintain a secure grasp on the mug.",
                            "The robot does not succeed in firmly gripping the cup.",
                            "The robot has trouble holding the mug securely.",
                            "The robot is unsuccessful in gripping the cup tightly.",
                            "The robot fails to get a proper hold of the mug.",
                            "The robot could not grasp the cup with a secure grip."]
    category_2_sentences = ["The robot tries to grasp the cup by the handle",    
                            "The robot attempts to grab the mug by its handle.",
                            "The robot is trying to pick up the mug using the handle.",
                            "The robot aims to grasp the cup via the handle.",
                            "The robot is working on grabbing the mug from the handle.",
                            "The robot tries to hold the cup by its handle.",
                            "The robot attempts to seize the mug using the handle.",
                            "The robot is making an effort to grasp the handle of the cup.",
                            "The robot focuses on holding the mug through its handle.",
                            "The robot is trying to take hold of the mug by the handle.",
                            "The robot endeavors to grip the cup using its handle.",
                            "The robot is aiming to clutch the mug by the handle.",
                            "The robot tries to pick the mug up from its handle.",
                            "The robot makes an effort to grab hold of the cup via the handle.",
                            "The robot attempts to grasp the mug’s handle to lift it.",
                            "The robot works on seizing the mug by means of its handle."]
    category_3_sentences = ["The robot tries to grasp the cup by the interior",
                            "The robot attempts to grab the cup from the inside.",
                            "The robot is trying to pick up the mug by its inner surface.",
                            "The robot aims to grasp the cup from within.",
                            "The robot is working on grabbing the mug by its interior.",
                            "The robot tries to hold the cup by its inner section.",
                            "The robot attempts to seize the mug using its rim.",
                            "The robot is making an effort to grasp the inner part of the cup.",
                            "The robot focuses on holding the mug by the rim and inside.",
                            "The robot is trying to take hold of the cup from the inside.",
                            "The robot endeavors to grip the mug from the inner area.",
                            "The robot is aiming to clutch the cup using its interior.",
                            "The robot tries to pick the mug up by holding the rim.",
                            "The robot makes an effort to grab hold of the cup using its inner surface.",
                            "The robot attempts to grasp the mug by its rim and inner part.",
                            "The robot works on seizing the cup through its interior." ]

    categories = [category_1_sentences, category_2_sentences, category_3_sentences]
 
    ## get the eval dataset
    train_config, fsdp_config = TRAIN_CONFIG(), FSDP_CONFIG()
    update_config((train_config, fsdp_config), **kwargs)
    dataset_config = generate_dataset_config(train_config, kwargs)
    if 'bag' in dataset_config.data_path:
        task_name = 'GraspBag'
    elif 'cup' in dataset_config.data_path:
        task_name = 'GraspCup'
    if 'peft_model_name' in kwargs:
        
        model, processor = load_model_and_processor(kwargs['model_name'],kwargs['peft_model_name'], task_name)
    else: 
        model, processor = load_model_and_processor(kwargs['model_name'], task_name=task_name)
    model.init_dataset_config(dataset_config)
    processor.init_dataset_config(dataset_config)
    # dataset = get_preprocessed_dataset(processor, dataset_config, split=dataset_config.test_split)
    # val_dl_kwargs = get_dataloader_kwargs(
    #     train_config, dataset, processor, dataset_config.test_split
    # )
    # print("length of dataset_train", len(dataset))
    # # custom_data_collator = get_custom_data_collator(processor, dataset_config)
    # custom_data_collator = get_custom_eval_data_collator(processor, dataset_config)
    # if custom_data_collator:
    #     print("custom_data_collator is used")
    #     val_dl_kwargs["collate_fn"] = custom_data_collator
    # print("val_dl_kwargs", val_dl_kwargs)
    intra_category_similarities = [calculate_similarities(model, processor, cat) for cat in categories]
    intra_similarities = {metric: np.concatenate([sim[metric] for sim in intra_category_similarities]) for metric in ["llama_vlm"]}
    inter_category_similarities = {"llama_vlm": []}
    for i, cat1 in enumerate(categories):
        for j, cat2 in enumerate(categories):
            if i >= j:
                continue
            for s1 in cat1:
                for s2 in cat2:
                    inter_category_similarities["llama_vlm"].append(vlm_similarity(s1, s2, model, processor))
    inter_similarities = {metric: np.array(inter_category_similarities[metric]) for metric in ["llama_vlm"]}

    # T-test and Visualization
    for metric in ["llama_vlm"]:
        # t_stat, p_value = ttest_ind(intra_similarities[metric], inter_similarities[metric])
        # print(f"T-test p-value ({metric}): {p_value:.5f}")
        plt.figure()
        plt.hist(intra_similarities[metric], bins=20, alpha=0.5, label=f"Intra-category {metric}")
        plt.hist(inter_similarities[metric], bins=20, alpha=0.5, label=f"Inter-category {metric}")
        plt.xlabel("Similarity Score")
        plt.ylabel("Frequency")
        plt.legend()
        plt.show()
    import json
    with open('vlm_intra_similarities.json', 'w') as f:
        ## convert numpy array to list
        intra_similarities = {k: v.tolist() for k, v in intra_similarities.items()}
        json.dump(intra_similarities, f)
    with open('vlm_inter_similarities.json', 'w') as f:
        inter_similarities = {k: v.tolist() for k, v in inter_similarities.items()}
        json.dump(inter_similarities, f)
    # val_dl_kwargs["batch_size"] = 2
    # eval_dataloader = torch.utils.data.DataLoader(
    #         dataset,
    #         num_workers=train_config.num_workers_dataloader,
    #         pin_memory=True,
    #         shuffle = True, 
    #         **val_dl_kwargs,
    #     )
    # labels = []
    # predictions = []
    # for batch in eval_dataloader:
        # prediction = generate_first_stage_response(model, processor, batch, kwargs['use_sentence'])
        # prediction = generate_second_stage_response(model, processor, kwargs['temperature'], kwargs['top_p'], kwargs['use_sentence'], dataset_config)
        # labels.extend(label)
        # predictions.extend(prediction)
    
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


    # if dataset_config.answer_type == 'behavior':
    #     ## map handle to 0, rim to 1, failure to 2
        
    #     labels_num = torch.tensor([0 if 'handle' in label else 1 if 'interior' in label else 2 for label in labels])
    #     predictions_num = torch.tensor([0 if 'handle' in prediction else 1 if 'interior' in prediction else 2 for prediction in predictions])
    #     print('labels', labels_num)
    #     print('predictions', predictions_num)
    #     class_acc, matrix = confusion_matrix(labels_num, predictions_num, 3)
    #     results = {"class_handle": class_acc[0], 'class_rim': class_acc[1], 'class_failure': class_acc[2],
    #                "matrix": matrix}
    #     overall_acc = (labels_num == predictions_num).sum() / labels_num.size(0)
    # elif dataset_config.answer_type == "open-word":
    #     label_nums = []
    #     prediction_nums = []
    #     for label in labels:
    #         label_num = task_specific_metric(label)
    #         if label_num == 3:
    #             print('label', label)
    #         label_nums.append(label_num)
    #     for prediction in predictions:
    #         prediction_num = task_specific_metric(prediction)
    #         if prediction_num == 3:
    #             print('prediction', prediction)
    #         prediction_nums.append(prediction_num)
    #     labels_nums = torch.tensor(label_nums)
    #     prediction_nums = torch.tensor(prediction_nums)
    #     print('labels', labels_nums)
    #     print('predictions', prediction_nums)
    #     class_acc, matrix = confusion_matrix(labels_nums, prediction_nums, 4)
    #     results = {"class_handle": class_acc[0], 'class_rim': class_acc[1], 'class_failure': class_acc[2],
    #                'class_unknown': class_acc[3], "matrix": matrix}
    #     overall_acc = (labels_nums == prediction_nums).sum() / labels_nums.size(0)
    # else: 
    #     class_acc, matrix = confusion_matrix(labels_num, predictions_num, 2)
    #     results = {"class_acc_fail": class_acc[0], 'class_acc_success': class_acc[1], 
    #                 'class_acc_fnr':matrix[1,0], 'class_acc_fpr':matrix[0,1]}
    #     overall_acc = (labels_num == predictions_num).sum() / labels_num.size(0)
    # print("results", results)
    # print('overall_acc', overall_acc)   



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
