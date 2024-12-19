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

def process_config():
    yaml.YAML(typ="safe", pure=True)
    configs = yaml.load((Path(dreamer.__file__).parent/'../../configs/wm_cup_config.yaml').read_text())
    # final_config = Config(configs['defaults'])
    return configs

def load_model_and_processor(model_name: str, peft_model: str = None):
    """
    Load the model and processor based on the 11B or 90B model.
    """
    if model_name is None:
        model_name = DEFAULT_MODEL
    config = MllamaConfig.from_pretrained(model_name)
    wm_configs = process_config()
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
        # temperature = temperature, 
        # top_p = top_p,
        max_new_tokens=15 #512
    )
    print("the inference time is", time.time() - start_time)
    #  Clean up the output to remove system tokens
    ## check where  <|start_header_id|>assistant<|end_header_id|> first occur in the string output
    labels = batch['labels']
    ground_truth_labels = []
    for label in labels:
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
        
        model, processor = load_model_and_processor(kwargs['model_name'],kwargs['peft_model_name'])
    else: 
        model, processor = load_model_and_processor(kwargs['model_name'])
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
    print('labels', labels) 
    print('predictions', predictions)
    if kwargs['use_sentence']:
        labels = torch.tensor([1 if 'normal' in label or 'success' in label else 0 for label in labels])
        predictions = torch.tensor([1 if 'normal' in label  or 'success' in prediction else 0 for prediction in predictions])

    else:
        labels = torch.tensor([1 if label == 'success' else 0 for label in labels])
        predictions = torch.tensor([1 if prediction == 'success' else 0 for prediction in predictions])

    print('labels', labels)
    print('predictions', predictions)
    class_acc, matrix = confusion_matrix(labels, predictions, 2)
    results = {"class_acc_fail": class_acc[0], 'class_acc_success': class_acc[1], 
                'class_acc_fnr':matrix[1,0], 'class_acc_fpr':matrix[0,1]}
    overall_acc = (labels == predictions).sum() / labels.size(0)
    print("results", results)
    print('overall_acc', overall_acc)   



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
