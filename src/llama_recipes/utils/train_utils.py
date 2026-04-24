# Copyright (c) Meta Platforms, Inc. and affiliates.
# This software may be used and distributed according to the terms of the Llama 2 Community License Agreement.

import os
import time
import yaml
from contextlib import nullcontext
from pathlib import Path
from datetime import datetime
import contextlib


import torch
import torch.cuda.nccl as nccl
import torch.distributed as dist
from torch.distributed.fsdp import StateDictType
from torch.distributed.fsdp.sharded_grad_scaler import ShardedGradScaler
from tqdm import tqdm
from transformers import LlamaTokenizer
import json
from llama_recipes.utils.dataset_utils import get_custom_eval_data_collator

from llama_recipes.model_checkpointing import save_fsdp_model_checkpoint_full, save_model_and_optimizer_sharded, save_optimizer_checkpoint, save_peft_checkpoint, save_model_checkpoint
from llama_recipes.policies import fpSixteen,bfSixteen, get_llama_wrapper
from llama_recipes.utils.memory_utils import MemoryTrace
from accelerate.utils import is_xpu_available
try:
    from accelerate.utils import is_ccl_available
except ImportError:
    # In newer accelerate versions, this is moved or deprecated
    def is_ccl_available(): return False
from llama_recipes.utils.flop_utils import FlopMeasure
# from llama_recipes.finetuning_wm import eval
def set_tokenizer_params(tokenizer: LlamaTokenizer):
    tokenizer.pad_token_id = 0
    tokenizer.padding_side = "left"

@contextlib.contextmanager
def profile(cfg, local_rank=None):
    use_profiler: bool = cfg.use_profiler
    use_flop_counter: bool = cfg.flop_counter
    if use_flop_counter and use_profiler:
        raise ValueError("Cannot use both profiler and flop counter")
    if use_profiler:
        # profiler needs a warmup stage to get the accurate profiling results
        wait_step, warmup_step, active_step = 1, 2, 3
        min_step = wait_step + warmup_step + active_step + 1
        if cfg.max_train_step > 0 and cfg.max_train_step < min_step:
            raise ValueError(f"pytorch profiler requires at least {min_step} train steps to finish the warm-up and recording stage, {wait_step} for wait_step, {warmup_step} for warmup_step, {active_step} for profiling step, please increase the max_train_step, current max_train_step {cfg.max_train_step}")
        print(f"pytorch profiling is activated and results will be saved in {cfg.profiler_dir}")
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ],
            schedule=torch.profiler.schedule(wait=wait_step, warmup=warmup_step, active=active_step, repeat=1),
            on_trace_ready=torch.profiler.tensorboard_trace_handler(
                cfg.profiler_dir
            ),
            profile_memory=True,
            with_stack=False,
            with_flops=True,
            record_shapes=True,
        ) as torch_profiler:
            yield torch_profiler
    elif use_flop_counter:
        if cfg.max_train_step > 0 and cfg.max_train_step <= cfg.flop_counter_start:
            raise ValueError(f"flop counter requires at least {cfg.flop_counter_start + 1} train steps, please increase the max_train_step, current max_train_step {cfg.max_train_step}")
        with FlopMeasure(rank=local_rank,warmup_step=cfg.flop_counter_start) as flop_counter:
            yield flop_counter
    else:
        torch_profiler = contextlib.nullcontext()
        yield None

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

def _decode_label_text(label, processor):
    if isinstance(label, str):
        return label.lower().strip()

    if isinstance(label, torch.Tensor):
        label_tensor = label.detach().cpu().view(-1)
        label_tensor = label_tensor[label_tensor != -100]
        if label_tensor.numel() == 0:
            return ""
        token_ids = label_tensor.tolist()
    elif isinstance(label, (list, tuple)):
        token_ids = [int(x) for x in label if isinstance(x, (int, float)) and int(x) != -100]
        if len(token_ids) == 0:
            return ""
    else:
        return str(label).lower().strip()

    try:
        return processor.decode(token_ids, skip_special_tokens=True).lower().strip()
    except TypeError:
        return processor.decode(token_ids).lower().strip()


def generate_text_from_image(
    model, processor, batch, device_id, temperature: float, top_p: float
):
    """
    Generate text from an image using the model and processor.
    """
    inputs = batch.to(device_id)
    generation_inputs = {k: v for k, v in inputs.items() if k != "labels"}
    # inputs = batch
    temperature = 0.0
    # top_p = 0.9
    # start_time = time.time()
    outputs = model.generate(
        **generation_inputs,
        # temperature = temperature, 
        # top_p = top_p,
        max_new_tokens=50 #512
    )
    # print("the inference time is", time.time() - start_time)
    #  Clean up the output to remove system tokens
    ## check where  <|start_header_id|>assistant<|end_header_id|> first occur in the string output
    labels = batch['labels']
    ground_truth_labels = []
    for label in labels:
        ground_truth_labels.append(_decode_label_text(label, processor))
    start_header_id = "<|start_header_id|>assistant<|end_header_id|>"
    end_header_id = "<|eot_id|>"
    ## check if the start_header_id is in the output
    
    ## save prediction as a list
    predictions = []
    for i, output in enumerate(outputs):
        generated_tokens = output
        if "input_ids" in generation_inputs:
            prompt_len = generation_inputs["input_ids"][i].shape[0]
            generated_tokens = output[prompt_len:]
        raw_output = processor.decode(generated_tokens)
        cleaned_output = raw_output.strip().lower()

        if start_header_id in raw_output:
            start_index = raw_output.rfind(start_header_id)
            assistant_output = raw_output[start_index + len(start_header_id):].strip()
            end_index = assistant_output.find(end_header_id)
            cleaned_output = assistant_output if end_index == -1 else assistant_output[:end_index]
            cleaned_output = cleaned_output.strip().lower()
            cleaned_output = cleaned_output.replace(".", "")
            # if "fail" in cleaned_output:
            #     cleaned_output = "failure"
            # elif "success" in cleaned_output:
            #     cleaned_output = "success"
            # elif "normal" in cleaned_output:
            #     cleaned_output = "normal"
            # else:
            #     cleaned_output = "none"
        predictions.append(cleaned_output)
    return ground_truth_labels, predictions

def confusion_matrix(y_true, y_pred, num_classes):
    conf_matrix = torch.zeros(num_classes, num_classes, dtype=torch.int64)
    for t, p in zip(y_true.view(-1), y_pred.view(-1)):
        conf_matrix[t.long(), p.long()] += 1
    conf_matrix_norm = conf_matrix / conf_matrix.sum(dim=1, keepdim=True)
    conf_matrix_no_nan = torch.where(torch.isnan(conf_matrix_norm), torch.zeros_like(conf_matrix_norm), conf_matrix_norm)
    return torch.diag(conf_matrix_no_nan), conf_matrix_no_nan


def infer_task_name(data_path: str) -> str:
    data_path_lower = str(data_path).lower()
    if 'cup' in data_path_lower:
        return 'GraspCup'
    if 'bag' in data_path_lower:
        return 'GraspBag'
    if 'fork' in data_path_lower:
        return 'GraspFork'
    if 'cube' in data_path_lower or 'stack' in data_path_lower:
        return 'StackCube'
    return 'UnknownTask'


def _open_word_class_names(task_name: str):
    if 'cube' in task_name.lower() or 'stack' in task_name.lower():
        return {
            0: "unknown",
            1: "success",
            2: "fail_to_grasp",
            3: "no_progress_to_green",
            4: "grasp_no_placement",
            5: "brief_contact_then_fall",
            6: "drop_before_contact",
            7: "no_release",
            8: "regrasp_attempt",
            9: "no_attempt",
        }
    return {
        0: "handle",
        1: "rim",
        2: "failure",
        3: "unknown",
    }


def _build_class_metrics(class_acc, class_name_map):
    results = {}
    for class_idx in sorted(class_name_map.keys()):
        results[f"class_{class_idx}_{class_name_map[class_idx]}"] = class_acc[class_idx]
    return results

def task_specific_metric(text, task_name="GraspCup"):
    text_lower = text.lower()
    if 'cup' in task_name.lower():
        keywords = {
            0: ["handle", "grasp handle", "by the handle"],
            1: ["inside", "interior", "inner", "rim", "by the rim", "within"],
            2: ["fail", "unable", "struggle", "incomplete",  "did not", "could not", "cannot", "does not", "unsuccessful", "ineffective", "not succeed", "not manage", "has trouble"],
        }
    elif 'bag' in task_name.lower():
        keywords = {
            2: ["fail", "unable", "struggle", "did not", "could not", "does not", "cannot", "incomplete", "unsuccessful", "trouble", "not succeed", "not manage", "ineffective"],
            0: ["corner", "edge", "side", "outer", "border"],
            1: ["center", "midsection", "middle", "central", "core", "midpoint"],
        }
    elif 'fork' in task_name.lower():
        if 'bowl' in text_lower:
            keywords = {
                1: ["fail", "unable", "struggle", "did not", "could not", "does not", "cannot", "outside", "incomplete", "unsuccessful", "trouble", "not succeed", "not manage", "ineffective"],
                0: ["inside", "inner", "in", ""]
            }
        else: 
            
            keywords = {
                2: ["fail", "unable", "struggle", "did not", "could not", "does not", "cannot", "incomplete", "unsuccessful", "trouble", "not succeed", "not manage", "ineffective"],
                0: ["handle"],
                1: ["tines", "prong"]
            }
    elif 'stack' in task_name.lower():
        # Checked in order — first match wins, so most specific patterns come first.
        keywords = {
            9: [  # No attempt whatsoever
                "does not attempt", "makes no movement", "remains stationary",
                "does not initiate", "does not reach for", "does not engage",
                "makes no effort", "shows no grasping", "no movement toward",
                "no attempt to grasp",
            ],
            8: [  # Misplaces but attempts a regrasp/correction
                "regrasp", "regrips", "regrip", "corrective regrasp",
                "picks it back up", "misplaces", "places the red cube incorrectly",
                "incorrect placement", "second attempt",
            ],
            7: [  # Grasps and transports but never releases
                "does not release", "without releasing", "gripper does not open",
                "gripper remains closed", "retains its grip", "keeps holding",
                "does not open the gripper", "does not let go", "maintains its grip",
            ],
            6: [  # Drops before any contact with green cube
                "falls without contacting", "falls without touching",
                "falls before reaching", "drops the red cube short",
                "falls clear of", "no contact is made", "prematurely",
                "does not contact the green cube", "falls away from the green cube",
                "released too early",
            ],
            5: [  # Brief contact then falls off
                "falls off", "topples off", "slides off", "unstable and falls",
                "briefly contacts", "momentarily", "tipping over", "collapses",
                "does not remain in place", "tips over after", "stack collapses",
            ],
            3: [  # Fails to grasp AND makes no progress toward green cube
                "does not reach the green cube", "no progress toward the green cube",
                "task remains incomplete", "stacking task is not completed",
                "stacking attempt is abandoned", "stacking execution is not carried out",
                "stacking motion is not executed", "stacking sequence is not initiated",
                "does not approach the green cube",
            ],
            4: [  # Successfully grasps but fails to complete placement
                "picks up the red cube but fails", "grasps the red cube but",
                "lifts the red cube but", "stops short of completing",
                "stacking motion is not finished", "stacking sequence is interrupted",
                "does not complete the stacking", "does not finish the stacking",
                "placement on the green cube is not achieved",
                "does not bring it to the green cube",
            ],
            2: [  # Fails to grasp at all
                "fails to grasp", "cannot grasp", "unable to grasp",
                "cannot achieve a firm grasp", "cannot close its gripper",
                "fails to secure the red cube", "without success", "unable",
                "could not", "cannot", "did not", "fail", "failed",
            ],
            1: [  # Full success
                "successfully places", "successfully stacks", "successfully lifts and stacks",
                "places it on top", "stacks it onto", "stacked on top",
                "stable placement on top", "securely on top of the green cube",
                "on top of the green cube", "completes the stacking",
                "successfully",
            ],
        }
    elif 'pick' in task_name.lower():
        # Mapping based on the Pick-and-Place failure modes provided
        keywords = {
        1: [  # Full success: Precise placement on target
            "successfully places", "precisely on the green circle", "accurately onto",
            "correctly on the green circle", "squarely on the green circle",
            "achieves the placement goal", "accurately reaching the target",
            "successfully picks up", "successfully moves", "deposits it precisely",
        ],
        2: [  # Offset failure: Wrong target or displaced position
            "position offset", "wrong target location", "away from the green circle",
            "displaced position", "misses the green circle", "incorrect position shifted",
            "location that does not match", "incorrect goal location", "shifted from the target",
            "ends placement at an offset",
        ],
        3: [  # Trajectory deviation: Lateral, rotational, or curved path
            "laterally deviated", "trajectory curves sideways", "rotational deviation",
            "path curves", "motion is deflected", "veers off course", "swings off toward",
            "deflected arc", "angular deviation", "path is rotated",
        ],
        4: [  # Scale/Overshoot failure: Overshooting or undershooting the target
            "overshoots", "too far", "scaled too large", "stops short of",
            "underscaled motion", "motion amplitude is too large", "amplitude is too large",
            "beyond the green circle", "falls short of the target", "oversized trajectory",
        ],
        5: [  # Initialization failure: Shifted starting position
            "shifted starting position", "wrong initial position", "corrupted starting pose",
            "incorrect initial position", "incorrect starting configuration",
            "offset starting point", "initial pose error", "start position shift",
            "approaches from a shifted", "initial location",
        ],
            # Note: Keywords for 6-9 can be inherited from common failures or left empty
            # if the "pick" task logic only generates 1-5 in your specific dataset.
        }
    else:
        keywords = {
            2: ["fail", "unable", "unsuccessful", "could not", "cannot", "did not"],
            0: ["success", "successful", "normal"],
        }
    for label, terms in keywords.items():
        if any(term in text_lower for term in terms):
            return label
    if 'cube' in task_name.lower() or 'stack' in task_name.lower():
        return 0
    return 3
def eval(model, eval_dataloader,device_id, processor, dataset_config,split): 
    labels = []
    predictions = []
    for batch in eval_dataloader:
        label, prediction = generate_text_from_image(model, processor, batch,device_id, temperature=0.0, top_p=0.9)
        labels.extend(label)
        predictions.extend(prediction)
    ## compute the matrix, precision, recall, fpr, npr
    ## the labels are success or failure, the predictions are success or failure
    # print('labels', labels) 
    # print('predictions', predictions)
    if dataset_config.answer_type == 'snippet':
        labels_num = torch.tensor([1 if 'success' in label or 'normal' in label else 0 for label in labels])
        predictions_num = torch.tensor([1 if 'success' in prediction or 'normal' in prediction else 0 for prediction in predictions])
        class_acc, matrix = confusion_matrix(labels_num, predictions_num, 2)
        results = {
            "class_0_negative": class_acc[0],
            "class_1_positive": class_acc[1],
            "matrix": matrix,
        }
        overall_acc = (labels_num == predictions_num).sum() / labels_num.size(0)
    
    elif dataset_config.answer_type == 'behavior':
        ## map handle to 0, rim to 1, failure to 2
        task_name = infer_task_name(dataset_config.data_path)
        if task_name == 'GraspCup': 
            
            labels_num = torch.tensor([0 if 'handle' in label else 1 if 'interior' in label else 2 for label in labels])
            predictions_num = torch.tensor([0 if 'handle' in prediction else 1 if 'interior' in prediction else 2 for prediction in predictions])
        elif task_name == 'GraspBag':
            labels_num = torch.tensor([0 if 'edge' in label else 1 if 'middle' in label else 2 for label in labels])
            predictions_num = torch.tensor([0 if 'edge' in prediction else 1 if 'middle' in prediction else 2 for prediction in predictions])
        else:
            labels_num = torch.tensor([task_specific_metric(label, task_name=task_name) for label in labels])
            predictions_num = torch.tensor([task_specific_metric(prediction, task_name=task_name) for prediction in predictions])
        print('labels', labels_num)
        print('predictions', predictions_num)
        class_acc, matrix = confusion_matrix(labels_num, predictions_num, 3)
        if task_name == 'GraspBag':
            class_name_map = {0: 'edge', 1: 'middle', 2: 'failure'}
        else:
            class_name_map = {0: 'handle', 1: 'rim', 2: 'failure'}
        results = _build_class_metrics(class_acc, class_name_map)
        results["matrix"] = matrix
        overall_acc = (labels_num == predictions_num).sum() / labels_num.size(0)
    elif dataset_config.answer_type == "category":
        results_table = {}
        for i, label in enumerate(labels):
            label_list = json.loads(label)
            pred_list = json.loads(predictions[i])
            if split == 'test':
                print('label_list', label_list)
                print('pred_list', pred_list)
            if not isinstance(pred_list, list):
                print('pred_list_wrong', pred_list)
                continue 
            
            results = calculate_metrics(label_list, pred_list)
            for key in results.keys():
                if key not in results_table:
                    results_table[key] = []
                results_table[key].append(results[key])
        ## average 
        results = {key: sum(value) / len(value) for key, value in results_table.items()}
        overall_acc = sum(results_table['Exact Match']) / len(results_table['Exact Match'])
        print('results', results)
        print('overall_acc', overall_acc)
            ## compute the overlapped regions between two list
    elif dataset_config.answer_type == "open-word":
        label_nums = []
        prediction_nums = []
        task_name = infer_task_name(dataset_config.data_path)
        for label in labels:
            label_num = task_specific_metric(label, task_name=task_name)
            if label_num == 0:
                print('label', label)
            label_nums.append(label_num)
        for prediction in predictions:
            # if split == 'test':
                # print('prediction', prediction)
            prediction_num = task_specific_metric(prediction, task_name=task_name)
            if prediction_num == 0:
                print('prediction', prediction)
            prediction_nums.append(prediction_num)
        labels_nums = torch.tensor(label_nums)
        prediction_nums = torch.tensor(prediction_nums)
        print('labels', labels_nums)
        print('predictions', prediction_nums)
        class_name_map = _open_word_class_names(task_name)
        num_classes = max(class_name_map.keys()) + 1
        class_acc, matrix = confusion_matrix(labels_nums, prediction_nums, num_classes)
        results = _build_class_metrics(class_acc, class_name_map)
        results["matrix"] = matrix
        overall_acc = (labels_nums == prediction_nums).sum() / labels_nums.size(0)
    else:
        labels_num = torch.tensor([1 if 'success' in label or 'normal' in label else 0 for label in labels])
        predictions_num = torch.tensor([1 if 'success' in prediction or 'normal' in prediction else 0 for prediction in predictions])
        class_acc, matrix = confusion_matrix(labels_num, predictions_num, 2)
        results = {
            "class_0_negative": class_acc[0],
            "class_1_positive": class_acc[1],
            "matrix": matrix,
        }
        overall_acc = (labels_num == predictions_num).sum() / labels_num.size(0)
    print("results", results)
    print('overall_acc', overall_acc)   
    return results, overall_acc
def train(model, train_dataloader,eval_dataloader, tokenizer, optimizer, lr_scheduler, gradient_accumulation_steps, train_config, fsdp_config=None, local_rank=None, rank=None, wandb_run=None, processor = None, dataset_config = None, val_dl_kwargs = {}, dataset=None):
    """
    Trains the model on the given dataloader

    Args:
        model: The model to be trained
        train_dataloader: The dataloader containing the training data
        optimizer: The optimizer used for training
        lr_scheduler: The learning rate scheduler
        gradient_accumulation_steps: The number of steps to accumulate gradients before performing a backward/update operation
        num_epochs: The number of epochs to train for
        local_rank: The rank of the current node in a distributed setting
        train_config: The training configuration
        eval_dataloader: The dataloader containing the eval data
        tokenizer: tokenizer used in the eval for decoding the predicitons

    Returns: results dictionary containing average training and validation perplexity and loss
    """
    # Create a gradient scaler for fp16
    if train_config.use_fp16 and train_config.enable_fsdp:
        scaler = ShardedGradScaler()
    elif train_config.use_fp16 and not train_config.enable_fsdp:
        scaler = torch.cuda.amp.GradScaler()
    if train_config.enable_fsdp:
        world_size = int(os.environ["WORLD_SIZE"])

    # custom_data_collator = get_custom_data_collator(processor, dataset_config)
    if dataset_config is not None:
        custom_data_collator = get_custom_eval_data_collator(processor, dataset_config)
        if custom_data_collator:
            print("custom_data_collator is used")
            val_dl_kwargs["collate_fn"] = custom_data_collator
            
        custom_eval_dataloader = torch.utils.data.DataLoader(
                dataset,
                num_workers=train_config.num_workers_dataloader,
                pin_memory=True,
                **val_dl_kwargs,
            )

    autocast = torch.cuda.amp.autocast if train_config.use_fp16 else nullcontext
    train_prep = []
    train_loss = []
    val_prep = []
    val_loss =[]

    if train_config.save_metrics:
        if not os.path.exists(train_config.output_dir):
            os.makedirs(train_config.output_dir, exist_ok=True)
        metrics_filename = f"{train_config.output_dir}/metrics_data_{local_rank}-{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.json"
        train_step_perplexity = []
        train_step_loss = []
        val_step_loss = []
        val_step_perplexity = []
        val_step_accuracy = []

    epoch_times = []
    checkpoint_times = []
    results = {}
    best_val_loss = float("inf")
    total_train_steps = 0
    max_steps_reached = False  # Flag to indicate max training steps reached
    # Start the training loop
    for epoch in range(train_config.num_epochs):
        # results_eval, overall_acc = eval(model, custom_eval_dataloader, local_rank, processor, dataset_config, split='test')
        
        print(f"Starting epoch {epoch}/{train_config.num_epochs}")
        print(f"train_config.max_train_step: {train_config.max_train_step}")
        # stop when the maximum number of training steps is reached
        if max_steps_reached:
            break
        epoch_start_time = time.perf_counter()
        with MemoryTrace() as memtrace:  # track the memory usage
            model.train()
            total_loss = 0.0
            total_length = len(train_dataloader)//gradient_accumulation_steps
            pbar = tqdm(colour="blue", desc=f"Training Epoch: {epoch+1}", total=total_length, dynamic_ncols=True)
            with profile(train_config,local_rank) as profile_context:
                for step, batch in enumerate(train_dataloader):
                    total_train_steps += 1
                    # stop when the maximum number of training steps is reached
                    if train_config.max_train_step > 0 and total_train_steps > train_config.max_train_step:
                        max_steps_reached = True
                        if not train_config.enable_fsdp or local_rank==0:
                            print("max training steps reached, stopping training, total train steps finished: ", total_train_steps-1)
                        break
                    for key in batch.keys():
                        if train_config.enable_fsdp:
                            if is_xpu_available():
                                batch[key] = batch[key].to(torch.device(f"xpu:{local_rank}"))
                            else:
                                batch[key] = batch[key].to(local_rank)
                        else:
                            if is_xpu_available():
                                batch[key] = batch[key].to('xpu:0')
                            elif torch.cuda.is_available():
                                batch[key] = batch[key].to('cuda:0')
                    with autocast():
                        loss = model(**batch).loss
                    total_loss += loss.detach().float()
                    loss = loss / gradient_accumulation_steps
                    if train_config.save_metrics:
                        train_step_loss.append(loss.detach().float().item())
                        train_step_perplexity.append(float(torch.exp(loss.detach().float())))
                    if train_config.use_fp16:
                        # if fp16 is enabled, use gradient scaler to handle gradient update
                        scaler.scale(loss).backward()
                        if (step + 1) % gradient_accumulation_steps == 0 or step == len(train_dataloader) - 1:
                            if train_config.gradient_clipping and train_config.gradient_clipping_threshold > 0.0:
                                scaler.unscale_(optimizer)
                                if train_config.enable_fsdp:
                                    model.clip_grad_norm_(train_config.gradient_clipping_threshold)
                                else:
                                    torch.nn.utils.clip_grad_norm_(model.parameters(), train_config.gradient_clipping_threshold)
                            scaler.step(optimizer)
                            scaler.update()
                            optimizer.zero_grad()
                            pbar.update(1)
                    else:
                        # regular backpropagation when fp16 is not used
                        loss.backward()
                        if (step + 1) % gradient_accumulation_steps == 0 or step == len(train_dataloader) - 1:
                            if train_config.gradient_clipping and train_config.gradient_clipping_threshold > 0.0:
                                if train_config.enable_fsdp:
                                    model.clip_grad_norm_(train_config.gradient_clipping_threshold)
                                else:
                                    torch.nn.utils.clip_grad_norm_(model.parameters(), train_config.gradient_clipping_threshold)
                            optimizer.step()
                            optimizer.zero_grad()
                            pbar.update(1)
                    if train_config.use_profiler or train_config.flop_counter:
                        profile_context.step()
                    if train_config.flop_counter and profile_context.is_done():
                        TFlops = profile_context.get_flops_per_sec() / 1e12
                    if wandb_run:
                        if not train_config.enable_fsdp or rank==0:
                            wandb_run.log({
                                'train/epoch': epoch + 1,
                                'train/step': epoch * len(train_dataloader) + step,
                                'train/loss': loss.detach().float(),
                            })

                    pbar.set_description(f"Training Epoch: {epoch+1}/{train_config.num_epochs}, step {step}/{len(train_dataloader)} completed (loss: {loss.detach().float()})")

                    if train_config.save_metrics:
                        save_to_json(metrics_filename, train_step_loss, train_loss, train_step_perplexity, train_prep, val_step_loss, val_loss, val_step_perplexity, val_prep)
                pbar.close()

        epoch_end_time = time.perf_counter()-epoch_start_time
        epoch_times.append(epoch_end_time)
        # Reducing total_loss across all devices if there's more than one CUDA device
        if is_xpu_available() and (torch.xpu.device_count() > 1 and train_config.enable_fsdp):
            dist.all_reduce(total_loss, op=dist.ReduceOp.SUM)
        elif torch.cuda.device_count() > 1 and train_config.enable_fsdp:
            dist.all_reduce(total_loss, op=dist.ReduceOp.SUM)
        train_epoch_loss = total_loss / len(train_dataloader)
        if train_config.enable_fsdp:
            train_epoch_loss = train_epoch_loss/world_size
        train_perplexity = torch.exp(train_epoch_loss)

        train_prep.append(float(train_perplexity))
        train_loss.append(float(train_epoch_loss))

        if not train_config.enable_fsdp or rank==0:
            memtrace.print_stats()

        # Update the learning rate as needed
        lr_scheduler.step()
        should_save_model = train_config.save_model
        if train_config.run_validation:
            # results_eval, overall_acc = eval(model, custom_eval_dataloader, local_rank, processor, dataset_config, split='test')
            # print('results_eval', results_eval)
            eval_ppl, eval_epoch_loss, temp_val_loss, temp_step_perplexity = evaluation(model, train_config, eval_dataloader, local_rank, tokenizer, wandb_run)
            if train_config.save_metrics:
                val_step_loss.extend(temp_val_loss)
                val_step_perplexity.extend(temp_step_perplexity)
                # val_step_accuracy.append(overall_acc)
            should_save_model = train_config.save_model # and eval_epoch_loss < best_val_loss
        
        checkpoint_start_time = time.perf_counter()
        if should_save_model:
            if train_config.enable_fsdp:
                dist.barrier()
            if train_config.use_peft:
                if train_config.enable_fsdp:
                    if rank==0:
                        print(f"we are about to save the PEFT modules")
                else:
                    print(f"we are about to save the PEFT modules")
                save_peft_checkpoint(model, train_config.output_dir + f"/peft_checkpoint_{epoch+1}")
                if train_config.enable_fsdp:
                    if rank==0:
                        print(f"PEFT modules are saved in {train_config.output_dir} directory")
                else:
                    print(f"PEFT modules are saved in {train_config.output_dir} directory")

            else:
                if not train_config.enable_fsdp:
                    save_model_checkpoint(model, train_config.output_dir)
                    
                elif fsdp_config.checkpoint_type == StateDictType.FULL_STATE_DICT:
                    print(" Saving the FSDP model checkpoint using FULL_STATE_DICT")
                    print("=====================================================")
                    save_fsdp_model_checkpoint_full(
                        model, optimizer, rank, train_config, epoch=epoch
                    )
                    
                    if train_config.save_optimizer:
                        print(" Saving the FSDP optimizer using FULL_STATE_DICT")
                        print("=====================================================")
                        save_optimizer_checkpoint(
                            model, optimizer, rank, train_config, epoch=epoch
                        )
                    
                elif fsdp_config.checkpoint_type == StateDictType.SHARDED_STATE_DICT:

                    if train_config.save_optimizer:
                        print(" Saving the FSDP model checkpoints using SHARDED_STATE_DICT")
                        print("=====================================================")
                        save_model_and_optimizer_sharded(model, rank, train_config, optim=optimizer)
                    else:
                        print(" Saving the FSDP model checkpoints and optimizer using SHARDED_STATE_DICT")
                        print("=====================================================")
                        save_model_and_optimizer_sharded(model, rank, train_config)

                    
            if train_config.enable_fsdp:
                dist.barrier()
        checkpoint_end_time = time.perf_counter() - checkpoint_start_time
        checkpoint_times.append(checkpoint_end_time)

        if train_config.run_validation:
            if eval_epoch_loss < best_val_loss:
                best_val_loss = eval_epoch_loss
                if train_config.enable_fsdp:
                    if rank==0:
                        print(f"best eval loss on epoch {epoch+1} is {best_val_loss}")
                else:
                        print(f"best eval loss on epoch {epoch+1} is {best_val_loss}")
            val_loss.append(float(eval_epoch_loss))
            val_prep.append(float(eval_ppl))
        if train_config.enable_fsdp:
            if rank==0:
                print(f"Epoch {epoch+1}: train_perplexity={train_perplexity:.4f}, train_epoch_loss={train_epoch_loss:.4f}, epoch time {epoch_end_time}s")
        else:
            print(f"Epoch {epoch+1}: train_perplexity={train_perplexity:.4f}, train_epoch_loss={train_epoch_loss:.4f}, epoch time {epoch_end_time}s")

        # Saving the results every epoch to plot later
        if train_config.save_metrics:
            save_to_json(metrics_filename, train_step_loss, train_loss, train_step_perplexity, train_prep, val_step_loss, val_loss, val_step_perplexity, val_prep)

    avg_epoch_time = sum(epoch_times)/ len(epoch_times)
    avg_checkpoint_time = sum(checkpoint_times)/ len(checkpoint_times) if len(checkpoint_times) > 0 else 0
    avg_train_prep = sum(train_prep)/len(train_prep)
    avg_train_loss = sum(train_loss)/len(train_loss)
    if train_config.run_validation:
        avg_eval_prep = sum(val_prep)/len(val_prep)
        avg_eval_loss = sum(val_loss)/len(val_loss)

    results['avg_train_prep'] = avg_train_prep
    results['avg_train_loss'] = avg_train_loss
    if train_config.run_validation:
        results['avg_eval_prep'] = avg_eval_prep
        results['avg_eval_loss'] = avg_eval_loss
    results["avg_epoch_time"] = avg_epoch_time
    results["avg_checkpoint_time"] = avg_checkpoint_time
    if train_config.save_metrics:
        results["metrics_filename"] = metrics_filename
    if train_config.flop_counter:
        results["model_tflops"]= TFlops
    #saving the training params including fsdp setting for reference.
    if train_config.enable_fsdp and not train_config.use_peft and rank==0:
        save_train_params(train_config, fsdp_config, rank)

    return results

def evaluation(model,train_config, eval_dataloader, local_rank, tokenizer, wandb_run):
    """
    Evaluates the model on the given dataloader

    Args:
        model: The model to evaluate
        eval_dataloader: The dataloader containing the evaluation data
        local_rank: The rank of the current node in a distributed setting
        tokenizer: The tokenizer used to decode predictions

    Returns: eval_ppl, eval_epoch_loss
    """
    if train_config.enable_fsdp:
        world_size = int(os.environ["WORLD_SIZE"])
    model.eval()
    eval_preds = []
    val_step_loss = []
    val_step_perplexity = []
    eval_loss = 0.0  # Initialize evaluation loss
    total_eval_steps = 0
    with MemoryTrace() as memtrace:
        for step, batch in enumerate(tqdm(eval_dataloader,colour="green", desc="evaluating Epoch", dynamic_ncols=True)):
            total_eval_steps += 1
            # stop when the maximum number of eval steps is reached
            if train_config.max_eval_step > 0 and total_eval_steps > train_config.max_eval_step:
                if not train_config.enable_fsdp or local_rank==0:
                    print("max eval steps reached, stopping evaluation, total_eval_steps: ", total_eval_steps - 1)
                break
            for key in batch.keys():
                if train_config.enable_fsdp:
                    batch[key] = batch[key].to(local_rank)
                else:
                    if is_xpu_available():
                        batch[key] = batch[key].to('xpu:0')
                    else:
                        batch[key] = batch[key].to('cuda:0')
            # Ensure no gradients are computed for this scope to save memory
            with torch.no_grad():
                # Forward pass and compute loss
                outputs = model(**batch)
                loss = outputs.loss
                if train_config.save_metrics:
                    val_step_loss.append(loss.detach().float().item())
                    val_step_perplexity.append(float(torch.exp(loss.detach().float())))

                eval_loss += loss.detach().float()
            # Decode predictions and add to evaluation predictions list
            preds = torch.argmax(outputs.logits, -1)
            eval_preds.extend(
                tokenizer.batch_decode(preds.detach().cpu().numpy(), skip_special_tokens=True)
            )

    # If there's more than one CUDA device, reduce evaluation loss across all devices
    if is_xpu_available() and (torch.xpu.device_count() > 1 and train_config.enable_fsdp):
        dist.all_reduce(eval_loss, op=dist.ReduceOp.SUM)
    if torch.cuda.device_count() > 1 and train_config.enable_fsdp:
        dist.all_reduce(eval_loss, op=dist.ReduceOp.SUM)

    # Compute average loss and perplexity
    eval_epoch_loss = eval_loss / len(eval_dataloader)
    if train_config.enable_fsdp:
        eval_epoch_loss = eval_epoch_loss/world_size
    eval_ppl = torch.exp(eval_epoch_loss)

    # Print evaluation metrics
    if train_config.enable_fsdp:
        if local_rank==0:
            print(f" {eval_ppl=} {eval_epoch_loss=}")
    else:
        print(f" {eval_ppl=} {eval_epoch_loss=}")

    if wandb_run:
        wandb_run.log({
                        'eval/perplexity': eval_ppl,
                        'eval/loss': eval_epoch_loss,
                    }, commit=False)

    return eval_ppl, eval_epoch_loss, val_step_loss, val_step_perplexity

def freeze_transformer_layers(model, num_layer):
   for i, layer in enumerate(model.model.layers):
            if i < num_layer:
                for param in layer.parameters():
                    param.requires_grad = False


def check_frozen_layers_peft_model(model):
     for i, layer in enumerate(model.base_model.model.model.layers):
            for name, param in layer.named_parameters():
                print(f"Layer {i}, parameter {name}: requires_grad = {param.requires_grad}")


def setup():
    """Initialize the process group for distributed training"""
    if is_ccl_available():
        # distributed training on xpus
        dist.init_process_group("ccl")
    else:
        dist.init_process_group("nccl")


def setup_environ_flags(rank):
    """Set environment flags for debugging purposes"""
    os.environ["TORCH_SHOW_CPP_STACKTRACES"] = str(1)
    os.environ["NCCL_ASYNC_ERROR_HANDLING"] = str(1)
    # os.environ["TORCH_DISTRIBUTED_DEBUG"] = "DETAIL"
    # This flag will help with CUDA memory fragmentations that can lead into OOM in some cases.
    # Note this is only available in PyTorch Nighlies (as of July 30 2023)
    # os.environ['PYTORCH_CUDA_ALLOC_CONF']='expandable_segments:True'
    if rank == 0:
        print(f"--> Running with torch dist debug set to detail")


def cleanup():
    """Clean up the process group after training"""
    dist.destroy_process_group()


def clear_gpu_cache(rank=None):
    """Clear the GPU cache for all ranks"""
    if rank == 0:
        print(f"Clearing GPU cache for all ranks")
    if is_xpu_available():
        torch.xpu_empty_cache()
    else:
        torch.cuda.empty_cache()


def get_parameter_dtypes(model):
    """Get the data types of model parameters"""
    parameter_dtypes = {}
    for name, parameter in model.named_parameters():
        parameter_dtypes[name] = parameter.dtype
    return parameter_dtypes

def print_model_size(model, config, rank: int = 0) -> None:
    """
    Print model name, the number of trainable parameters and initialization time.

    Args:
        model: The PyTorch model.
        model_name (str): Name of the model.
        init_time_start (float): Initialization start time.
        init_time_end (float): Initialization end time.
        rank (int, optional): Current process's rank. Defaults to 0.
    """
    if rank == 0:
        print(f"--> Model {config.model_name}")
        total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"\n--> {config.model_name} has {total_params / 1e6} Million params\n")




def get_policies(cfg, rank):
    """Get the policies for mixed precision and fsdp wrapping"""


    verify_bfloat_support = ((
    torch.version.cuda
    and torch.cuda.is_bf16_supported()
    and torch.version.cuda >= "11.0"
    and dist.is_nccl_available()
    and nccl.version() >= (2, 10)
    ) or
    (is_xpu_available()))


    mixed_precision_policy = None
    wrapping_policy = None

    # Mixed precision
    if cfg.mixed_precision:
        bf16_ready = verify_bfloat_support

        if bf16_ready and not cfg.use_fp16:
            mixed_precision_policy = bfSixteen
            if rank == 0:
                print(f"bFloat16 enabled for mixed precision - using bfSixteen policy")
        elif cfg.use_fp16:
            mixed_precision_policy = fpSixteen
            if rank == 0:
                print(f"FP16 enabled")
        else:
            print(f"bFloat16 support not present. Using FP32, and not mixed precision")
    wrapping_policy = get_llama_wrapper()
    return mixed_precision_policy, wrapping_policy

def save_train_params(train_config, fsdp_config, rank):
    """
    This function saves the train_config and FSDP config into a train_params.yaml.
    This will be used by converter script in the inference folder to fetch the HF model name or path.
    It also would be hepful as a log for future references.
    """
    # Convert the train_config and fsdp_config objects to dictionaries,
    # converting all values to strings to ensure they can be serialized into a YAML file
    train_config_dict = {k: str(v) for k, v in vars(train_config).items() if not k.startswith('__')}
    fsdp_config_dict = {k: str(v) for k, v in vars(fsdp_config).items() if not k.startswith('__')}
    # Merge the two dictionaries into one
    train_params_dict = {**train_config_dict, **fsdp_config_dict}
    # Construct the folder name (follwoing FSDP checkpointing style) using properties of the train_config object
    folder_name = (
    train_config.dist_checkpoint_root_folder
    + "/"
    + train_config.dist_checkpoint_folder
    + "-"
    + train_config.model_name
    )

    save_dir = Path.cwd() / folder_name
    # If the directory does not exist, create it
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    # Convert the dictionary to a YAML string
    config_yaml = yaml.dump(train_params_dict, indent=4)
    file_name = os.path.join(save_dir,'train_params.yaml')

    # Check if there's a directory with the same name as the file
    if os.path.isdir(file_name):
        print(f"Error: {file_name} is a directory, not a file.")
    else:
        # Write the YAML string to the file
        with open(file_name, 'w') as f:
            f.write(config_yaml)
        if rank==0:
            print(f"training params are saved in {file_name}")

def save_to_json(output_filename, train_step_loss, train_epoch_loss, train_step_ppl, train_epoch_ppl, val_step_loss, val_epoch_loss, val_step_ppl, val_epoch_ppl):
    metrics_data = {
        "train_step_loss": train_step_loss,
        "train_epoch_loss": train_epoch_loss,
        "train_step_perplexity": train_step_ppl,
        "train_epoch_perplexity": train_epoch_ppl,
        "val_step_loss": val_step_loss,
        "val_epoch_loss": val_epoch_loss,
        "val_step_perplexity": val_step_ppl,
        "val_epoch_perplexity": val_epoch_ppl
    }
    with open(output_filename, "w") as f:
        json.dump(metrics_data, f)
