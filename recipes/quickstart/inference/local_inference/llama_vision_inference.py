import argparse
import os
import sys

import torch
from accelerate import Accelerator
from PIL import Image as PIL_Image
from transformers import MllamaForConditionalGeneration, MllamaProcessor
# from llama_recipes.models.mllama_model import MllamaForConditionalGenerationWM, MllamaProcessorWM
from llama_recipes.utils.dataset_utils import (
    get_custom_data_collator,
    get_custom_eval_data_collator,
    get_preprocessed_dataset,
)
from llama_recipes.utils.config_utils import generate_dataset_config, update_config,get_dataloader_kwargs
from llama_recipes.inference.model_utils import load_model, load_peft_model
from llama_recipes.configs import (
    fsdp_config as FSDP_CONFIG,
    # quantization_config as QUANTIZATION_CONFIG,
    train_config as TRAIN_CONFIG,
)
import fire
import time
import pickle
from llama_recipes.utils.train_utils import task_specific_metric
accelerator = Accelerator()

device = accelerator.device

# Constants
DEFAULT_MODEL = "meta-llama/Llama-3.2-11B-Vision-Instruct"


def load_model_and_processor(model_name: str, peft_model: str = None):
    """
    Load the model and processor based on the 11B or 90B model.
    """
    if model_name is None:
        model_name = DEFAULT_MODEL
   
    model = MllamaForConditionalGeneration.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            use_safetensors=True,
            device_map=device,
        )
    if peft_model is not None:
        print("Loading PEFT model")
        model = load_peft_model(model, peft_model)
    
    processor = MllamaProcessor.from_pretrained(model_name, use_safetensors=True)

    model, processor = accelerator.prepare(model, processor)
    return model, processor


def generate_text_from_image(
    model, processor, batch, index, temperature: float, top_p: float
):
    """
    Generate text from an image using the model and processor.
    """
    # images = batch["images"]
    ## delete the image key from the inputs
    # del batch['images']
    inputs = batch.to(device)
    temperature = 0.0
    # top_p = 0.9
    start_time = time.time()
 
    outputs = model.generate(
        **inputs, 
        # temperature = temperature, 
        # temperature = 0.01,
        # do_sample = False,
        # top_p = top_p,
        # temperature = 0.01,
        max_new_tokens=50 #512
    )
    print("the inference time is", time.time() - start_time)
    #  Clean up the output to remove system tokens
    ## check where  <|start_header_id|>assistant<|end_header_id|> first occur in the string output
    labels = batch['labels']
    ground_truth_labels = []
    for label in labels:
        # if 'success' in label:
        #     ground_truth_labels.append('success')
        # elif 'failure' in label:
        #     ground_truth_labels.append('failure')
        ground_truth_labels.append(label.lower())
    start_header_id = "<|start_header_id|>assistant<|end_header_id|>"
    end_header_id = "<|eot_id|>"
    ## check if the start_header_id is in the output
    ## save prediction as a list
    predictions = []
    for output in outputs:
        raw_output = processor.decode(output)

        if start_header_id in raw_output:
            start_index = raw_output.find(start_header_id)
            assistant_output = raw_output[start_index + len(start_header_id):].strip()
            end_index = assistant_output.find(end_header_id)
            cleaned_output = assistant_output[:end_index].strip().lower()
            # cleaned_output = cleaned_output.replace(".", "")
            ## if output is "the task is a failure", we need further process to extract the failure/success word
            print('cleaned_output', cleaned_output)
            # if "failure" in cleaned_output:
            #     cleaned_output = "failure"
            # elif "success" in cleaned_output:
            #     cleaned_output = "success"
            # else:
            #     cleaned_output = "none"
                
        predictions.append(cleaned_output)
    # for i in range(len(ground_truth_labels)):
        # if ground_truth_labels[i] !=  predictions[i]:
            ## save image
            # image = images[i][0]
            # image = image.permute(1,2,0)
            # image = image.cpu().numpy()
            # image = PIL_Image.fromarray(image)
            # image.save(f'./{ground_truth_labels[i]}_{predictions[i]}_{index + i}.png')
    return ground_truth_labels, predictions
# def task_specific_metric(text):
#     keywords = {
#         2: ["fail", "unable", "struggle", "did not", "could not", "but", "does not", "not fully", "unsuccessful", "not yet successfully", "trouble", "not succeed", "not manage"],
#         0: ["handle", "grasp handle", "by the handle"],
#         1: ["inside", "interior", "inner", "rim", "by the rim", "within"],
#     }
#     for label, terms in keywords.items():
#         if any(term in text.lower() for term in terms):
#             return label
#     return 3
def confusion_matrix(y_true, y_pred, num_classes):
        conf_matrix = torch.zeros(num_classes, num_classes, dtype=torch.int64)
        for t, p in zip(y_true.view(-1), y_pred.view(-1)):
            conf_matrix[t.long(), p.long()] += 1
        conf_matrix_norm = conf_matrix / conf_matrix.sum(axis=1, keepdims=True)
        conf_matrix_no_nan = torch.where(torch.isnan(conf_matrix_norm), torch.zeros_like(conf_matrix_norm), conf_matrix_norm)
        return torch.diag(conf_matrix_no_nan), conf_matrix_no_nan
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
    if 'peft_model_name' in kwargs:
        print('peft_model_name', kwargs['peft_model_name'])
        model, processor = load_model_and_processor(kwargs['model_name'],kwargs['peft_model_name'])
    else: 
        model, processor = load_model_and_processor(kwargs['model_name'])

    dataset = get_preprocessed_dataset(processor, dataset_config, split=dataset_config.test_split)
    val_dl_kwargs = get_dataloader_kwargs(
        train_config, dataset, processor, "train"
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
    index = 0
    for batch in eval_dataloader:
        print('batch from eval dataloader', batch.keys())
        label, prediction = generate_text_from_image(model, processor, batch, index, kwargs['temperature'], kwargs['top_p'])
        index += 2
        labels.extend(label)
        predictions.extend(prediction)
    ## compute the matrix, precision, recall, fpr, npr
    ## the labels are success or failure, the predictions are success or failure
    print('labels', labels) 
    print('predictions', predictions)
    # labels = torch.tensor([1 if "success" in label else 0 for label in labels])
    # prediction_tensor = []
    # for prediction in predictions:
    #     if "success" in prediction:
    #         prediction_tensor.append(1)
    #     elif "failure" in prediction:
    #         prediction_tensor.append(0)
    #     else:
    #         prediction_tensor.append(2)
    # predictions = torch.tensor(prediction_tensor)
    
    # print('labels', labels)
    # print('predictions', predictions)
    # class_acc, matrix = confusion_matrix(labels, predictions, 3)
    # results = {"class_acc_fail":matrix[0,0], 'class_acc_success':matrix[1,1], 
    #             'class_acc_fnr':1-matrix[0,0], 'class_acc_fpr':1-matrix[1,1]}
    # overall_acc = (labels == predictions).sum() / labels.size(0)
    # print("results", results)
    # print('overall_acc', overall_acc)   
    label_nums = []
    prediction_nums = []
    if dataset_config.answer_type == 'snippet':
        
        labels_num = torch.tensor([1 if 'success' in label else  0 for label in labels])
        predictions_num = torch.tensor([1 if 'success' in prediction else 0 for prediction in predictions])
    elif dataset_config.answer_type == 'behavior':
        ## map handle to 0, rim to 1, failure to 2
        
        labels_num = torch.tensor([0 if 'handle' in label else 1 if 'interior' in label else 2 for label in labels])
        predictions_num = torch.tensor([0 if 'handle' in prediction else 1 if 'interior' in prediction else 2 for prediction in predictions])
        print('labels', labels_num)
        print('predictions', predictions_num)
        class_acc, matrix = confusion_matrix(labels_num, predictions_num, 3)
        results = {"class_handle": class_acc[0], 'class_rim': class_acc[1], 'class_failure': class_acc[2],
                   "matrix": matrix}
        overall_acc = (labels_num == predictions_num).sum() / labels_num.size(0)
    elif dataset_config.answer_type in ['open-word','image', 'action']:
        task_name = 'GraspCup' if 'cup' in dataset_config.data_path else 'GraspBag'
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
        class_acc, matrix = confusion_matrix(labels_nums, prediction_nums, 4)
        results = {"class_handle": class_acc[0], 'class_rim': class_acc[1], 'class_failure': class_acc[2],
                   'class_unknown': class_acc[3], "matrix": matrix}
        overall_acc = (labels_nums == prediction_nums).sum() / labels_nums.size(0)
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
    path_name = 'bag_task_results/llama_action-finetuned_open-word_results6_1.pkl'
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
    fire.Fire(main)
