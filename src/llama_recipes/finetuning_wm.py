# Copyright (c) Meta Platforms, Inc. and affiliates.
# This software may be used and distributed according to the terms of the Llama 2 Community License Agreement.

import dataclasses
import csv
import os
import random
import re
from collections import Counter
from warnings import warn

import fire
import numpy as np
import torch
import torch.optim as optim
from accelerate.utils import is_xpu_available
from llama_recipes.utils.train_utils import eval
from llama_recipes.configs import (
    fsdp_config as FSDP_CONFIG,
    quantization_config as QUANTIZATION_CONFIG,
    train_config as TRAIN_CONFIG,
)
from llama_recipes.model_checkpointing import save_peft_checkpoint, save_model_checkpoint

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
import json

# def process_config():
#     yaml.YAML(typ="safe", pure=True)
#     configs = yaml.load((Path(dreamer.__file__).parent/'../../configs/wm_cup_config.yaml').read_text())
#     # final_config = Config(configs['defaults'])
#     return configs
def process_config(task_name='GraspCup', wm_config_path=None):
    yml = yaml.YAML(typ="safe", pure=True)
    if wm_config_path is not None:
        return yml.load(Path(wm_config_path).read_text())

    if 'Cup' in task_name:
        configs = yml.load((Path(dreamer.__file__).parent / '../../configs/wm_cup_config.yaml').read_text())
    elif 'Bag' in task_name:
        configs = yml.load((Path(dreamer.__file__).parent / '../../configs/wm_bag_config.yaml').read_text())
    elif 'Fork' in task_name:
        configs = yml.load((Path(dreamer.__file__).parent / '../../configs/wm_fork_config.yaml').read_text())
    elif 'PickCube' in task_name:
        configs = yml.load((Path(dreamer.__file__).parent / '../../configs/wm_pickcube_config.yaml').read_text())
    else:
        raise ValueError(
            f"Could not infer WM config from task_name='{task_name}'. "
            "Provide --wm_config_path /absolute/path/to/wm_config.yaml"
        )
    return configs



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

    local_rank = None
    rank = None
    world_size = None
    device_id = torch.device("cpu")
    if is_xpu_available():
        device_id = torch.xpu.current_device()
    elif torch.cuda.is_available():
        device_id = torch.cuda.current_device()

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
    dataset_config = generate_dataset_config(train_config, kwargs)
    if config.model_type == "mllama":
        if train_config.use_wm:
            is_vision = True
            config = MllamaConfig.from_pretrained(train_config.model_name)
            wm_config_path = kwargs.get('wm_config_path', None)
            task_name = None
            if 'bag' in dataset_config.data_path.lower():
                task_name = 'GraspBag'
            elif 'cup' in dataset_config.data_path.lower():
                task_name = 'GraspCup'
            elif 'fork' in dataset_config.data_path.lower():
                task_name = 'GraspFork'
            elif 'pickcube' in dataset_config.data_path.lower():
                task_name = 'PickCube'
            elif wm_config_path is None:
                raise ValueError(
                    "Could not infer task from dataset path. "
                    "Please pass --wm_config_path for custom datasets."
                )

            wm_configs = process_config(task_name=task_name or 'Custom', wm_config_path=wm_config_path)
            # wm_configs = process_config()
            # edit_config = MllamaWMConfig(config, wm_configs)
            config.wm_config = wm_configs
            # config.vision_config['vision_output_dim'] = 512
            # kwargs = dict(vision_output_dim=512)
            # update_config((config.vision_config,), **kwargs)
            model = MllamaForConditionalGenerationWM.from_pretrained(
                    train_config.model_name,
                    torch_dtype=torch.float16 if train_config.quantization else torch.bfloat16,
                    config = config,
                    use_safetensors=True,
                    quantization_config=bnb_config,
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
        if torch.cuda.is_available():
            model.wm_model.to(device_id)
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
                    # MllamaCrossAttentionDecoderLayer,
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
    custom_eval_data_collator = get_custom_eval_data_collator(dataset_processer, dataset_config)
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

    metrics_train_dataloader = train_dataloader
    if custom_eval_data_collator:
        metrics_train_dl_kwargs = dict(train_dl_kwargs)
        metrics_train_dl_kwargs["collate_fn"] = custom_eval_data_collator
        metrics_train_dataloader = torch.utils.data.DataLoader(
            dataset_train,
            num_workers=train_config.num_workers_dataloader,
            pin_memory=True,
            **metrics_train_dl_kwargs,
        )

    eval_dataloader = None
    metrics_eval_dataloader = None
    val_dl_kwargs = {}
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

        metrics_val_dl_kwargs = dict(val_dl_kwargs)
        if custom_eval_data_collator:
            metrics_val_dl_kwargs["collate_fn"] = custom_eval_data_collator
        metrics_eval_dataloader = torch.utils.data.DataLoader(
            dataset_val,
            num_workers=train_config.num_workers_dataloader,
            pin_memory=True,
            **metrics_val_dl_kwargs,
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
        processor = processor,
        dataset_config = dataset_config,
        val_dl_kwargs=val_dl_kwargs,
        dataset = dataset_val
    )
    if not train_config.enable_fsdp or rank == 0:
        [print(f"Key: {k}, Value: {v}") for k, v in results.items()]
        if train_config.use_wandb:
            for k, v in results.items():
                wandb_run.summary[k] = v
    if train_config.enable_fsdp:
        import torch.distributed as dist
        dist.barrier()
    if train_config.use_peft:
        if train_config.enable_fsdp:
            if rank==0:
                print(f"we are about to save the PEFT modules")
        else:
            print(f"we are about to save the PEFT modules")
        save_peft_checkpoint(model, train_config.output_dir + '/last_peft/')
        if train_config.enable_fsdp:
            if rank==0:
                print(f"PEFT modules are saved in {train_config.output_dir} directory")
        else:
            print(f"PEFT modules are saved in {train_config.output_dir} directory")


## add evaluation here to directly evaluate the results of the model

    results, overall_acc = eval(model, metrics_train_dataloader, device_id, processor, dataset_config, split ='train')
    eval_results, eval_overall_acc = None, None
    if metrics_eval_dataloader is not None:
        eval_results, eval_overall_acc = eval(model, metrics_eval_dataloader, device_id, processor, dataset_config, split ='test')
    file_name = 'no_hist_results_test_update_test.csv'

    def _to_python(value):
        if isinstance(value, torch.Tensor):
            return value.item() if value.numel() == 1 else value.detach().cpu().tolist()
        return value

    def _metric_sort_key(metric_key):
        match = re.match(r"^class_(\d+)_", metric_key)
        if match:
            return (0, int(match.group(1)), metric_key)
        return (1, metric_key)

    def _metric_columns(*metric_dicts):
        metric_keys = set()
        for metric_dict in metric_dicts:
            if not metric_dict:
                continue
            for key in metric_dict.keys():
                if key == 'matrix':
                    continue
                metric_keys.add(key)
        return sorted(metric_keys, key=_metric_sort_key)

    metric_columns = _metric_columns(results, eval_results)

    def _build_row(group, metrics, group_overall_acc):
        metrics = metrics or {}
        scalar_metrics = {k: _to_python(v) for k, v in metrics.items()}
        row = {
            'group': group,
            'start_index': dataset_config.start_index,
            'type': 'hist',
            'history_length': dataset_config.start_index,
            'sample_size': 16,
            'answer_type': dataset_config.answer_type,
            'overall_acc': _to_python(group_overall_acc),
            'metrics_json': json.dumps(scalar_metrics, ensure_ascii=True),
        }
        for key in metric_columns:
            row[key] = scalar_metrics.get(key, '')
        return row

    fieldnames = [
        'group', 'start_index', 'type', 'history_length', 'sample_size',
        'answer_type', 'overall_acc', *metric_columns, 'metrics_json'
    ]

    reset_file = dataset_config.start_index == 0 or not os.path.exists(file_name)
    mode = 'w' if reset_file else 'a'
    with open(file_name, mode, newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if reset_file:
            writer.writeheader()
        writer.writerow(_build_row('train', results, overall_acc))
        if eval_results is not None:
            writer.writerow(_build_row('test', eval_results, eval_overall_acc))


if __name__ == "__main__":
    fire.Fire(main)
