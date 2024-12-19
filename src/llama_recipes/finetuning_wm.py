# Copyright (c) Meta Platforms, Inc. and affiliates.
# This software may be used and distributed according to the terms of the Llama 2 Community License Agreement.

import dataclasses
import os
import random
from collections import Counter
from warnings import warn

import fire
import numpy as np
import torch
import torch.optim as optim
from accelerate.utils import is_xpu_available

from llama_recipes.configs import (
    fsdp_config as FSDP_CONFIG,
    quantization_config as QUANTIZATION_CONFIG,
    train_config as TRAIN_CONFIG,
)
from llama_recipes.data.concatenator import ConcatDataset
from llama_recipes.policies import AnyPrecisionAdamW, apply_fsdp_checkpointing
from llama_recipes.models.mllama_model import MllamaForConditionalGenerationWM, MllamaWMProcessor, MllamaWMImageProcessor, MllamaConfig
from llama_recipes.utils import fsdp_auto_wrap_policy
from llama_recipes.utils.config_utils import (
    check_fsdp_config,
    generate_dataset_config,
    generate_peft_config,
    get_dataloader_kwargs,
    update_config,
)
from llama_recipes.utils.dataset_utils import (
    get_custom_data_collator,
    get_custom_eval_data_collator,
    get_preprocessed_dataset,
)


from llama_recipes.utils.fsdp_utils import hsdp_device_mesh
from llama_recipes.utils.train_utils import (
    clear_gpu_cache,
    freeze_transformer_layers,
    get_policies,
    print_model_size,
    setup,
    setup_environ_flags,
    train,
)
import ruamel.yaml as yaml
from pathlib import Path
import dreamer.dreamer
import torch.nn as nn
from dreamer.dreamer import Dreamer
from peft import get_peft_model, PeftModel
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, ShardingStrategy
from torch.distributed.fsdp.fully_sharded_data_parallel import CPUOffload
from torch.optim.lr_scheduler import StepLR
from transformers import (
    AutoConfig,
    AutoProcessor,
    AutoTokenizer,
    BitsAndBytesConfig,
    LlamaForCausalLM,
    MllamaForConditionalGeneration,
)
from transformers.models.llama.modeling_llama import LlamaDecoderLayer
from transformers.models.mllama.modeling_mllama import (
    MllamaCrossAttentionDecoderLayer,
    MllamaSelfAttentionDecoderLayer,
    MllamaVisionEncoderLayer,
)

def process_config():
    yaml.YAML(typ="safe", pure=True)
    configs = yaml.load((Path(dreamer.__file__).parent/'../../configs/wm_cup_config.yaml').read_text())
    # final_config = Config(configs['defaults'])
    return configs

def generate_text_from_image(
    model, processor, batch, device_id, temperature: float, top_p: float
):
    """
    Generate text from an image using the model and processor.
    """
    inputs = batch.to(device_id)
    temperature = 0.0
    # top_p = 0.9
    # start_time = time.time()
    outputs = model.generate(
        **inputs, 
        # temperature = temperature, 
        # top_p = top_p,
        max_new_tokens=15 #512
    )
    # print("the inference time is", time.time() - start_time)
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
            if "fail" in cleaned_output:
                cleaned_output = "failure"
            elif "success" in cleaned_output:
                cleaned_output = "success"
            elif "normal" in cleaned_output:
                cleaned_output = "normal"
            else:
                cleaned_output = "none"
        predictions.append(cleaned_output)
    return ground_truth_labels, predictions

def confusion_matrix(y_true, y_pred, num_classes):
    conf_matrix = torch.zeros(num_classes, num_classes, dtype=torch.int64)
    for t, p in zip(y_true.view(-1), y_pred.view(-1)):
        conf_matrix[t.long(), p.long()] += 1
    conf_matrix_norm = conf_matrix / conf_matrix.sum(axis=1, keepdims=True)
    conf_matrix_no_nan = torch.where(torch.isnan(conf_matrix_norm), torch.zeros_like(conf_matrix_norm), conf_matrix_norm)
    return torch.diag(conf_matrix_no_nan), conf_matrix_no_nan
    
def eval(model, device_id, val_dl_kwargs,processor, dataset_config,  train_config,split):
   
    dataset = get_preprocessed_dataset(processor, dataset_config, split=split)
    val_dl_kwargs = get_dataloader_kwargs(
        train_config, dataset, processor, split
    )
    print( 'length of dataset', len(dataset))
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
        label, prediction = generate_text_from_image(model, processor, batch, device_id, temperature=0.0, top_p=0.9)
        labels.extend(label)
        predictions.extend(prediction)
    ## compute the matrix, precision, recall, fpr, npr
    ## the labels are success or failure, the predictions are success or failure
    # print('labels', labels) 
    # print('predictions', predictions)
    labels = torch.tensor([1 if 'success' in label or 'normal' in label else 0 for label in labels])
    predictions = torch.tensor([1 if 'success' in prediction or 'normal' in prediction else 0 for prediction in predictions])
    print('labels', labels)
    print('predictions', predictions)
    class_acc, matrix = confusion_matrix(labels, predictions, 2)
    ## convert tensor to numpy array of class_acc, matrix
    class_acc = class_acc.cpu().numpy()
    matrix = matrix.cpu().numpy()
    results = {"TN": class_acc[0], 'TP': class_acc[1], 
                'FN':matrix[1,0], 'FP':matrix[0,1]}
    overall_acc = (labels == predictions).sum() / labels.size(0)
    ## dump the results in json
  
    print("results", results)
    print('overall_acc', overall_acc)   
    return results, overall_acc

def fsdp_auto_wrap_policy_with_wm(model, transformer_layer_names, exclude_module_names=[]):
    import functools

    from torch.distributed.fsdp.wrap import _or_policy, lambda_auto_wrap_policy, transformer_auto_wrap_policy
    for name, param in model.named_parameters():
        if param.dtype == torch.float32:
            print(f"Parameter: {name}, Dtype: {param.dtype}")
    def lambda_policy_fn(module):
        # Exclude modules by class name
        module_class_name = module.__class__.__name__
      
        if module_class_name in exclude_module_names:
            # print(module_class_name, module)
            return False
        # if getattr(module, "weight", None) is None or not module.weight.requires_grad:
            # print(module_class_name, module)
            # return False
        # Original criteria for wrapping
        if (
            len(list(module.named_children())) == 0
            and getattr(module, "weight", None) is not None
            and module.weight.requires_grad
        ):
            return True
        return False


    lambda_policy = functools.partial(lambda_auto_wrap_policy, lambda_fn=lambda_policy_fn)
    transformer_wrap_policy = functools.partial(
        transformer_auto_wrap_policy,
        transformer_layer_cls=set(transformer_layer_names)
    )

    auto_wrap_policy = functools.partial(_or_policy, policies=[lambda_policy, transformer_wrap_policy])
    return auto_wrap_policy
    # from torch.distributed.fsdp.wrap import _or_policy, lambda_auto_wrap_policy, transformer_auto_wrap_policy

    # def lambda_policy_fn(module):
    #     if (
    #         len(list(module.named_children())) == 0
    #         and getattr(module, "weight", None) is not None
    #         and module.weight.requires_grad
    #     ):
    #         return True
    #     return False

    # lambda_policy = functools.partial(lambda_auto_wrap_policy, lambda_fn=lambda_policy_fn)
    # transformer_wrap_policy = functools.partial(
    #     transformer_auto_wrap_policy,
    #     transformer_layer_cls=set(transformer_layer_names)
    # )

    # auto_wrap_policy = functools.partial(_or_policy, policies=[lambda_policy, transformer_wrap_policy])
    # return auto_wrap_policy
    # model.llama_model = FSDP(module.llama_model, mixed_precision=True, dtype=torch.bfloat16)
    # model.wm_model = FSDP(module.wm_model, mixed_precision=False, dtype=torch.float32)
    # return True  # Indicates that this module has been wrapped

    
def setup_wandb(train_config, fsdp_config, **kwargs):
    try:
        import wandb
    except ImportError:
        raise ImportError(
            "You are trying to use wandb which is not currently installed. "
            "Please install it using pip install wandb"
        )
    from llama_recipes.configs import wandb_config as WANDB_CONFIG

    wandb_config = WANDB_CONFIG()
    update_config(wandb_config, **kwargs)
    init_dict = dataclasses.asdict(wandb_config)
    run = wandb.init(**init_dict)
    run.config.update(train_config)
    run.config.update(fsdp_config, allow_val_change=True)
    return run


def main(**kwargs):
    # Update the configuration for the training and sharding process
    train_config, fsdp_config = TRAIN_CONFIG(), FSDP_CONFIG()
    update_config((train_config, fsdp_config), **kwargs)
    # Set the seeds for reproducibility
    if is_xpu_available():
        torch.xpu.manual_seed(train_config.seed)
    torch.manual_seed(train_config.seed)
    random.seed(train_config.seed)
    np.random.seed(train_config.seed)

    if train_config.enable_fsdp:
        setup()
        # torchrun specific
        local_rank = int(os.environ["LOCAL_RANK"])
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])

    if torch.distributed.is_initialized():
        if is_xpu_available():
            torch.xpu.set_device(local_rank)
        elif torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        clear_gpu_cache(local_rank)
        setup_environ_flags(rank)

    wandb_run = None

    if train_config.use_wandb:
        if not train_config.enable_fsdp or rank == 0:
            wandb_run = setup_wandb(train_config, fsdp_config, **kwargs)

    # setting quantization configs
    bnb_config = None
    if train_config.quantization:
        if type(train_config.quantization) == type(True):
            warn(
                "Quantization (--quantization) is a boolean, please specify quantization as '4bit' or '8bit'. Defaulting to '8bit' but this might change in the future.",
                FutureWarning,
            )
            train_config.quantization = "8bit"

        if train_config.quantization == "8bit" and train_config.enable_fsdp:
            raise ValueError(
                "8bit quantization is not supported with FSDP, please use 4bit quantization"
            )

        quant_config = QUANTIZATION_CONFIG()
        update_config(quant_config, **kwargs)
        bnb_config = quant_config.create_bnb_config(train_config.quantization)

    # Load the pre-trained model and setup its configuration
    use_cache = False if train_config.enable_fsdp else None
    config = AutoConfig.from_pretrained(train_config.model_name)
    if config.model_type == "mllama":
        if train_config.use_wm:
            is_vision = True
            config = MllamaConfig.from_pretrained(train_config.model_name)
            wm_configs = process_config()
            # edit_config = MllamaWMConfig(config, wm_configs)
            config.wm_config = wm_configs
            # config.vision_config['vision_output_dim'] = 512
            # kwargs = dict(vision_output_dim=512)
            # update_config((config.vision_config,), **kwargs)
            model = MllamaForConditionalGenerationWM.from_pretrained(
                    train_config.model_name,
                    torch_dtype=torch.bfloat16,
                    config = config,
                    use_safetensors=True,
                    device_map=(
                    "auto"
                    if train_config.quantization and not train_config.enable_fsdp
                    else None
                ),
                )
        
            # model.embed_output_dim = wm_configs['defaults']['dyn_deter'] + wm_configs['defaults']['dyn_stoch']
            # model.remove_vision_model()

            processor = MllamaWMProcessor.from_pretrained(
                        train_config.model_name,
                        device_map = (
                                "auto"
                                if train_config.quantization and not train_config.enable_fsdp
                                else None
                                    ),#device,  
                        use_safetensors=True)

            processor.image_processor = MllamaWMImageProcessor.from_pretrained(
                                        train_config.model_name,
                                        device_map = (
                                            "auto"
                                            if train_config.quantization and not train_config.enable_fsdp
                                            else None
                                        ),#device, 
                                        use_safetensors=True, 
                                        config = config.wm_config,
                                        new_type='MllamaWMImageProcessor')
            
                        
        else:
            is_vision = True
            model = MllamaForConditionalGeneration.from_pretrained(
                train_config.model_name,
                quantization_config=bnb_config,
                attn_implementation="sdpa" if train_config.use_fast_kernels else None,
                device_map=(
                    "auto"
                    if train_config.quantization and not train_config.enable_fsdp
                    else None
                ),
                torch_dtype=torch.float16 if train_config.use_fp16 else torch.bfloat16,
            )
            processor = AutoProcessor.from_pretrained(
                train_config.model_name
                if train_config.tokenizer_name is None
                else train_config.tokenizer_name
            )
            processor.tokenizer.padding_side = "right"
            model.supports_gradient_checkpointing = True
            model.language_model.supports_gradient_checkpointing = True
    elif config.model_type == "llama":
        is_vision = False
        model = LlamaForCausalLM.from_pretrained(
            train_config.model_name,
            quantization_config=bnb_config,
            use_cache=use_cache,
            attn_implementation="sdpa" if train_config.use_fast_kernels else None,
            device_map=(
                "auto"
                if train_config.quantization and not train_config.enable_fsdp
                else None
            ),
            torch_dtype=torch.float16 if train_config.use_fp16 else torch.bfloat16,
        )
    else:
        raise ValueError(
            f"Model type {config.model_type} is not supported. Please use llama or mllama model."
        )
    # Load the tokenizer and add special tokens
    tokenizer = AutoTokenizer.from_pretrained(
        train_config.model_name
        if train_config.tokenizer_name is None
        else train_config.tokenizer_name
    )
    if not tokenizer.pad_token_id:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # If there is a mismatch between tokenizer vocab size and embedding matrix,
    # throw a warning and then expand the embedding matrix
    if len(tokenizer) > model.get_input_embeddings().weight.shape[0]:
        print(
            "WARNING: Resizing the embedding matrix to match the tokenizer vocab size."
        )
        model.resize_token_embeddings(len(tokenizer))

    print_model_size(model, train_config, rank if train_config.enable_fsdp else 0)

    # Convert the model to bfloat16 if fsdp and pure_bf16 is enabled
    if (
        train_config.enable_fsdp
        and fsdp_config.pure_bf16
        and not train_config.quantization
    ):
        model.to(torch.bfloat16)
    if train_config.use_wm:
        model.initialize_vision_model()
    # import re
    # model_modules = str(model.modules)
    # pattern = r'\((\w+)\): Linear'
    # linear_layer_names = re.findall(pattern, model_modules)

    # names = []
    # # Print the names of the Linear layers
    # for name in linear_layer_names:
    #     names.append(name)
            # model.wm_model = model.wm_model#.to(torch.float32)
    if train_config.use_peft:
        # Load the pre-trained peft model checkpoint and setup its configuration
        if train_config.from_peft_checkpoint:
            model = PeftModel.from_pretrained(
                model, train_config.from_peft_checkpoint, is_trainable=True
            )
            peft_config = model.peft_config
        # Generate the peft config and start fine-tuning from original model
        else:
            peft_config = generate_peft_config(train_config, kwargs)
            model = get_peft_model(model, peft_config)
        if wandb_run:
            wandb_run.config.update(peft_config)
        model.print_trainable_parameters()

    hsdp_device_mesh_plan = None
    if (
        fsdp_config.hsdp
        and fsdp_config.sharding_strategy == ShardingStrategy.HYBRID_SHARD
    ):
        hsdp_device_mesh_plan = hsdp_device_mesh(
            replica_group_size=fsdp_config.replica_group_size,
            sharding_group_size=fsdp_config.sharding_group_size,
        )
        print("HSDP device mesh is ready")

    # setting up FSDP if enable_fsdp is enabled
    if train_config.enable_fsdp:
        check_fsdp_config(fsdp_config)

        if not train_config.use_peft and train_config.freeze_layers:
            freeze_transformer_layers(model, train_config.num_freeze_layers)

        mixed_precision_policy, wrapping_policy = get_policies(fsdp_config, rank)
        # Create the FSDP wrapper for MllamaSelfAttentionDecoderLayer,MllamaSelfAttentionDecoderLayer,MllamaVisionEncoderLayer in vision models
        if is_vision:
            my_auto_wrapping_policy = fsdp_auto_wrap_policy(
                model,
                [
                    MllamaSelfAttentionDecoderLayer,
                    MllamaSelfAttentionDecoderLayer,
                    MllamaVisionEncoderLayer,
                ],
            )
            # my_custom_auto_wrapping_policy = fsdp_auto_wrap_policy_with_wm(
            #     model,
            #     [
            #         MllamaSelfAttentionDecoderLayer,
            #         MllamaSelfAttentionDecoderLayer,
            #         MllamaVisionEncoderLayer,
            #     ],
            #     exclude_module_names=["Dreamer"]
            # )                                                          
        else:
            # Create the FSDP wrapper for LlamaDecoderLayer in text models
            my_auto_wrapping_policy = fsdp_auto_wrap_policy(model, [LlamaDecoderLayer])
        device_id = 0
        if is_xpu_available():
            device_id = torch.xpu.current_device()
        elif torch.cuda.is_available():
            device_id = torch.cuda.current_device()
        if train_config.use_wm:
            # model.wm_model = FSDP(
            # model.wm_model,
            # auto_wrap_policy=(
            #     None#my_auto_wrapping_policy if train_config.use_peft else wrapping_policy
            # ),
            # cpu_offload=(
            #     CPUOffload(offload_params=True)
            #     if fsdp_config.fsdp_cpu_offload
            #     else None
            # ),
            # mixed_precision=(
            #    None
            # ),
            # sharding_strategy=fsdp_config.sharding_strategy,
            # device_mesh=hsdp_device_mesh_plan,
            # device_id=device_id,
            # limit_all_gathers=True,
            # sync_module_states=train_config.low_cpu_fsdp,
            # param_init_fn=(
            #     (
            #         lambda module: module.to_empty(
            #             device=torch.device("cuda"), recurse=False
            #         )
            #     )
            #     if train_config.low_cpu_fsdp and rank != 0
            #     else None
            #     ),
            # )
            model.to(device_id)
            
            # model= FSDP(
            # model,#.language_model,
            # auto_wrap_policy=(
            #     my_auto_wrapping_policy#my_custom_auto_wrapping_policy#my_auto_wrapping_policy if train_config.use_peft else wrapping_policy
            # ),
            # cpu_offload=(
            #     CPUOffload(offload_params=True)
            #     if fsdp_config.fsdp_cpu_offload
            #     else None
            # ),
            # mixed_precision=(
            #     mixed_precision_policy if not fsdp_config.pure_bf16 else None
            # ),
            # sharding_strategy=fsdp_config.sharding_strategy,
            # device_mesh=hsdp_device_mesh_plan,
            # device_id=device_id,
            # limit_all_gathers=True,
            # sync_module_states=train_config.low_cpu_fsdp,
            # param_init_fn=(
            #     (
            #         lambda module: module.to_empty(
            #             device=torch.device("cuda"), recurse=False
            #         )
            #     )
            #     if train_config.low_cpu_fsdp and rank != 0
            #     else None
            #     ),
            # )
           
            # model.multi_modal_projector = FSDP(
            # model.multi_modal_projector,
            # auto_wrap_policy=(
            #     None #my_auto_wrapping_policy if train_config.use_peft else wrapping_policy
            # ),
            # cpu_offload=(
            #     CPUOffload(offload_params=True)
            #     if fsdp_config.fsdp_cpu_offload
            #     else None
            # ),
            # mixed_precision=(
            #     mixed_precision_policy if not fsdp_config.pure_bf16 else None
            # ),
            # sharding_strategy=fsdp_config.sharding_strategy,
            # device_mesh=hsdp_device_mesh_plan,
            # device_id=device_id,
            # limit_all_gathers=True,
            # sync_module_states=train_config.low_cpu_fsdp,
            # param_init_fn=(
            #     (
            #         lambda module: module.to_empty(
            #             device=torch.device("cuda"), recurse=False
            #         )
            #     )
            #     if train_config.low_cpu_fsdp and rank != 0
            #     else None
            #     ),
            # )
            # # model = FSDP(model)
        else:
            model = FSDP(
                model,
                auto_wrap_policy=(
                    my_auto_wrapping_policy if train_config.use_peft else wrapping_policy
                ),
                cpu_offload=(
                    CPUOffload(offload_params=True)
                    if fsdp_config.fsdp_cpu_offload
                    else None
                ),
                mixed_precision=(
                    mixed_precision_policy if not fsdp_config.pure_bf16 else None
                ),
                sharding_strategy=fsdp_config.sharding_strategy,
                device_mesh=hsdp_device_mesh_plan,
                device_id=device_id,
                limit_all_gathers=True,
                sync_module_states=train_config.low_cpu_fsdp,
                param_init_fn=(
                    (
                        lambda module: module.to_empty(
                            device=torch.device("cuda"), recurse=False
                        )
                    )
                    if train_config.low_cpu_fsdp and rank != 0
                    else None
                ),
            )
        if fsdp_config.fsdp_activation_checkpointing:
            model.enable_input_require_grads()
            model.gradient_checkpointing_enable()
            apply_fsdp_checkpointing(model)
    elif not train_config.quantization and not train_config.enable_fsdp:
        if is_xpu_available():
            model.to("xpu:0")
        elif torch.cuda.is_available():
            model.to("cuda")
    dataset_config = generate_dataset_config(train_config, kwargs)
    print('dataset config', dataset_config.num_history_images)
    model.init_dataset_config(dataset_config)
    processor.init_dataset_config(dataset_config)
    if is_vision:
        dataset_processer = processor
    else:
        dataset_processer = tokenizer

    # Load and preprocess the dataset for training and validation

    dataset_train = get_preprocessed_dataset(
        dataset_processer,
        dataset_config,
        split="train",
    )
    if not train_config.enable_fsdp or rank == 0:
        print(f"--> Training Set Length = {len(dataset_train)}")
    dataset_val = get_preprocessed_dataset(
        dataset_processer,
        dataset_config,
        split="test",
    )
    if not train_config.enable_fsdp or rank == 0:
        print(f"--> Validation Set Length = {len(dataset_val)}")

    if train_config.batching_strategy == "packing":
        if is_vision:
            raise ValueError("Packing is not supported for vision datasets")
        else:
            dataset_train = ConcatDataset(
                dataset_train, chunk_size=train_config.context_length
            )

    train_dl_kwargs = get_dataloader_kwargs(
        train_config, dataset_train, dataset_processer, "train"
    )
    print("length of dataset_train", len(dataset_train))
    custom_data_collator = get_custom_data_collator(dataset_processer, dataset_config)
    if custom_data_collator:
        print("custom_data_collator is used")
        train_dl_kwargs["collate_fn"] = custom_data_collator
    # Create DataLoaders for the training and validation dataset
    train_dataloader = torch.utils.data.DataLoader(
        dataset_train,
        num_workers=train_config.num_workers_dataloader,
        pin_memory=True,
        **train_dl_kwargs,
    )
    print(f"--> Num of Training Set Batches loaded = {len(train_dataloader)}")

    eval_dataloader = None
    if train_config.run_validation:
        if train_config.batching_strategy == "packing":
            if is_vision:
                raise ValueError("Packing is not supported for vision datasets")
            else:
                dataset_val = ConcatDataset(
                    dataset_val, chunk_size=train_config.context_length
                )

        val_dl_kwargs = get_dataloader_kwargs(
            train_config, dataset_val, dataset_processer, "val"
        )
        if custom_data_collator:
            val_dl_kwargs["collate_fn"] = custom_data_collator

        eval_dataloader = torch.utils.data.DataLoader(
            dataset_val,
            num_workers=train_config.num_workers_dataloader,
            pin_memory=True,
            **val_dl_kwargs,
        )
        if len(eval_dataloader) == 0:
            raise ValueError(
                f"The eval set size is too small for dataloader to load even one batch. Please increase the size of eval set. ({len(eval_dataloader)=})"
            )
        else:
            print(f"--> Num of Validation Set Batches loaded = {len(eval_dataloader)}")

    # Initialize the optimizer and learning rate scheduler
    if fsdp_config.pure_bf16 and fsdp_config.optimizer == "anyprecision":
        optimizer = AnyPrecisionAdamW(
            model.parameters(),
            lr=train_config.lr,
            momentum_dtype=torch.bfloat16,
            variance_dtype=torch.bfloat16,
            use_kahan_summation=False,
            weight_decay=train_config.weight_decay,
        )
    else:
        optimizer = optim.AdamW(
            model.parameters(),
            lr=train_config.lr,
            weight_decay=train_config.weight_decay,
        )
    scheduler = StepLR(optimizer, step_size=1, gamma=train_config.gamma)
    results = train(
        model,
        train_dataloader,
        eval_dataloader,
        tokenizer,
        optimizer,
        scheduler,
        train_config.gradient_accumulation_steps,
        train_config,
        fsdp_config if train_config.enable_fsdp else None,
        local_rank if train_config.enable_fsdp else None,
        rank if train_config.enable_fsdp else None,
        wandb_run,
    )
    if not train_config.enable_fsdp or rank == 0:
        [print(f"Key: {k}, Value: {v}") for k, v in results.items()]
        if train_config.use_wandb:
            for k, v in results.items():
                wandb_run.summary[k] = v
    
    ## add evaluation here to directly evaluate the results of the model
  
    results, overall_acc = eval(model, device_id, val_dl_kwargs, processor, dataset_config, train_config, split ='train')
    eval_results, eval_overall_acc = eval(model, device_id, val_dl_kwargs, processor, dataset_config, train_config, split ='test')
    file_name = f'no_hist_results_test_update_test.csv'
    # dump the header into the csv if start_index =0, header is group, start_index, type, TN, TP, FN, FP, overall_acc where group is train/test, type is no_hist
    if dataset_config.start_index == 0:
        with open(file_name, 'w') as f:
            f.write('group,start_index,type,history_length,sample_size,TN,TP,FN,FP,overall_acc\n')
    with open(file_name, 'a') as f:
        f.write(f'train,{dataset_config.start_index},hist,{dataset_config.start_index},16,{results["TN"]},{results["TP"]},{results["FN"]},{results["FP"]},{overall_acc}\n')
        f.write(f'test,{dataset_config.start_index},hist,{dataset_config.start_index},16,{eval_results["TN"]},{eval_results["TP"]},{eval_results["FN"]},{eval_results["FP"]},{eval_overall_acc}\n')


if __name__ == "__main__":
    fire.Fire(main)
