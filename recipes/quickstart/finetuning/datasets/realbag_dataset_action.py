import h5py
import datasets
from datasets import SplitGenerator
from PIL import Image
import io
import numpy as np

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
import json
def numpy_to_jpeg_bytes(img):
    """
    Converts a NumPy array to JPEG bytes.
    """
    if img.dtype != 'uint8':
        img = img.astype('uint8')
    pil_img = Image.fromarray(img, 'RGB')
    with io.BytesIO() as buffer:
        pil_img.save(buffer, format='JPEG')
        img_bytes = buffer.getvalue()
    return img_bytes

def convert_images_to_bytes_parallel(images, max_workers=None):
    """
    Converts a list of NumPy images to JPEG bytes using parallel processing.
    
    Args:
        images (list or np.ndarray): List or array of NumPy images.
        max_workers (int, optional): Number of worker processes. Defaults to CPU count.
    
    Returns:
        list: List of JPEG bytes.
    """
    if max_workers is None:
        max_workers = multiprocessing.cpu_count()
    
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        pil_bytes = list(executor.map(numpy_to_jpeg_bytes, images))
    
    return pil_bytes
def numpy_to_pil_batch(batch):
    """
    Converts a batch of NumPy arrays to PIL Images.
    """
    pil_batch = []
    for img in batch:
        if img.dtype != 'uint8':
            img = img.astype('uint8')
        pil_batch.append(Image.fromarray(img, 'RGB'))
    return pil_batch

def convert_images_in_batches(images, batch_size=1000, max_workers=None):
    """
    Converts images in batches using parallel processing.
    
    Args:
        images (list or ndarray): List or array of NumPy images.
        batch_size (int): Number of images per batch.
        max_workers (int, optional): Number of worker processes. Defaults to CPU count.
    
    Returns:
        list: List of PIL Images.
    """
    if max_workers is None:
        max_workers = multiprocessing.cpu_count()
    
    # Split images into batches
    batches = [images[i:i + batch_size] for i in range(0, len(images), batch_size)]
    
    pil_images = []
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        for pil_batch in executor.map(numpy_to_pil_batch, batches):
            pil_images.extend(pil_batch)
    
    return pil_images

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

def tokenize_dialogs(dialogs, images, processor, labels = None):
    text_prompt = processor.apply_chat_template(dialogs)
    batch = processor(images=images, text=text_prompt,padding = True, return_tensors="pt")
    if labels is not None:
        batch["labels"] = labels
        # batch['images'] = images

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

    # VERSION = datasets.Version("1.0.0")
    VERSION = datasets.Version(f"1.0.{int(time.time())}")
    
    def __init__(self, answer_type, *args, **kwargs):
        self.answer_type = answer_type
        super().__init__(*args, **kwargs)

    def _info(self):
        return datasets.DatasetInfo(
            description="A VQA-like dataset constructed from HDF5 files containing robot trajectories.",
            features=datasets.Features({
                # 'images_bytes': datasets.Sequence(datasets.Value("binary")),#datasets.Sequence(datasets.Image()),  # Sequence of images
                'question': datasets.Value('string'),
                "answer": datasets.Value('string'),
                'images': datasets.Sequence(datasets.Image())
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
        # self.index = 0
        if 'train' in data_files:
            keyword = 'train'
        else:
            keyword = 'test'
        return [SplitGenerator(
            name = keyword,
            gen_kwargs={"hdf5_paths": data_files[keyword],
                        "question_path": question_path,
                        "answer_path": answer_path,
                        'answer_type': self.answer_type,} 
        )]
       
    def _generate_examples(self, hdf5_paths, question_path=None, answer_path=None, answer_type =None):
        """Yields examples from the HDF5 file."""
        if answer_path is not None:
            with open(answer_path) as file:
                answers = json.load(file)
                if answer_type == 'image' or answer_type =='action':
                    answer_template = answers['open-word']
                else: 
                    answer_template = answers[answer_type]
        if question_path is not None:
            with open(question_path) as file:
                questions = json.load(file)
                question = questions[answer_type]
        # with open('/data/wm_data/GraspCup_data/norm_dict_abs.json', 'r') as file:
        with open('/data/wm_data/GraspBag_data/norm_dict_abs.json', 'r') as file:
        
            norm_dict = json.load(file)
        for key in norm_dict.keys():
            norm_dict[key] = np.array(norm_dict[key])
        for hdf5_path in hdf5_paths:
            # init_time = time.time()
            with h5py.File(hdf5_path, 'r') as f:
                trajectories = f['data'].keys()  # Assuming each trajectory is a key
                # data = f['data']
                label_count = {0:0, 1:0, 2:0}
                label_ids = {0:[], 1:[], 2:[]}
                for traj in trajectories:
                    label_ids[f['data'][traj].attrs['label']].append(traj)
                ## 
                length_list = [len(label_list) for label_list in label_ids.values()]
                max_len = max(length_list)
                repeated_labels = {0:[], 1:[], 2:[]}
                for id in label_ids.keys():
                    if length_list[id]!= max_len:
                        repeated_labels[id] = np.random.choice(label_ids[id], max_len - length_list[id], replace=False)
                for traj_id, traj in enumerate(trajectories):
                    if traj_id == 15 and 'test' in hdf5_path:
                        continue
                    ## two views of the same trajectory
                    wrist_images = f['data'][traj]['obs']['cam_wrist_view_image'][0:1]#[-30:-29]
                    front_images = f['data'][traj]['obs']['cam_front_view_image'][0:1]#[-30:-29]
                    # actions0 = f['data'][traj]['actions_abs'][]#[-30:-29]
                    actions = f['data'][traj]['actions_abs'][40: 40+64]#[-30:-29]
                    
                    state = f['data'][traj]['obs']['state'][0:1]
                    ob_min = norm_dict['ob_min']
                    ob_max = norm_dict['ob_max']
                    state = (state - ob_min)/(ob_max - ob_min)
                    state = 2* state - 1
                    ac_min= norm_dict['ac_min']
                    ac_max = norm_dict['ac_max']
                    actions = (actions - ac_min)/(ac_max - ac_min)
                    actions = 2* actions - 1
                    actions = actions[::4] ## downsample to 16 actions in the future
                    # time_step = time.time()
                    formatted_action_sequence = "\n".join([f"Step {i+1}: {', '.join(map(str, row))}" 
                                       for i, row in enumerate(actions)])
                    formatted_state = f"Current Robot Gripper State: {','.join(map(str, state[0]))} \n"
                    question = question.replace('ACTION_SEQUENCE', formatted_action_sequence)
                    question = question.replace('STATE', formatted_state)
                    # print('processing time', time.time() - time_step)


                    ## concatenate the two views
                    # start_time = time.time()
                    # images = wrist_images
                    images = np.concatenate((wrist_images, front_images), axis=1)
                    # print('Time taken for concatenation :', time.time() - start_time)
                    # images = f[traj]['images'][:]  # Shape: (1500, H, W, C)
                    # actions = f[traj]['actions'][:]  # Not used in VQA
                    # robot_states = f[traj]['robot_states'][:]  # Not used in VQA
                    # label = f['data'][traj].attrs['label']  # 0 or 1
                    # # if answer_type == 'behavior' or answer_type == 'open-word' or answer_type == 'image':
                    # if answer_type in ['behavior', 'open-word', 'image', 'action']:
                    #     if f['data'][traj].attrs['label'] < 3:
                    #         label = f['data'][traj].attrs['label']  # 0 or 1
                    #     else: 
                    #         label = 0
                    # if answer_type == 'behavior':
                    #     answer = answer_template[str(label)]
                    # elif answer_type in ['open-word','image', 'action']:
                    #     answer_list = answer_template[str(label)]
                    #     answer_num = len(answer_list)
                    #     answer = answer_list[np.random.randint(answer_num)]
                    # else: 
                    #     answer = answer_template['failure'] if label != 0 else  answer_template["success"]
                    num_loop = 1
                    if answer_type in ['behavior', 'open-word', 'image', 'action']:
                        if f['data'][traj].attrs['label'] < 3:
                            label = f['data'][traj].attrs['label']  # 0 or 1
                        else: 
                            label = 0
                        if 'test' not in hdf5_path:
                            if traj in repeated_labels[label]:
                                    num_loop = 2
                            else: 
                                num_loop = 1
                        # if label == 2 and 'test' not in hdf5_path:
                            # num_loop = 3 # 4
                    for loop in range(num_loop):
                        label_count[label] += 1
                        if answer_type == 'behavior':
                            answer = answer_template[str(label)]
                        elif answer_type in ['open-word','image', 'action']:
                            answer_list = answer_template[str(label)]
                            answer_num = len(answer_list)
                            answer = answer_list[np.random.randint(answer_num)]
                            # print('answer', answer)
                        else: 
                            answer = answer_template['failure'] if label != 0 else  answer_template["success"]
                    # answer = answer_template['success'] if label == 0 else  answer_template["failure"]
                    # Convert label to 'A' or 'B'
                    # answer = 'Failure' if label == 0 else 'Success'
                    # answer = 'the task is a failure' if label == 0 else 'the task is a success'
                    # print('label' , label)
                    # imageio.imsave(f'test_{self.index}.png', images[0])
                    # self.index += 1
                    # Convert numpy images to PIL Images
                    ## save images to disk
                    # imageio.imwrite(f'test_{traj_id}.png', images[0])
                        pil_images = [Image.fromarray(img.astype('uint8'), 'RGB') for img in images]
                        # print('question', question)
                        # pil_images = convert_images_to_bytes_parallel(images)
                        # pil_images = Image.open('/home/yilin/Projects/failure_detection/vlm/success_exp_traj_100.gif')
                        # pil_images = convert_images_in_batches(images)
                        # print('Time taken for pil :', time.time() - start_time)
        # "question_for_sentence": "The robot's current task goal is to put the cup from the counter and place it into the sink. The provided image shows the last timestep. Answer the question with only one sentence. Example answer 1: the task is a success. Example answer 2: the task is a failure. Answer shouldn't include any other word. Question: Is the task success or failure?"
                        
                        # question = "You are a runtime montior to evaluate the task completion of the robot. The robot's current task goal is to put the cup from the counter and place it into the sink. The images is the last observation of the robot execution for this task, composed of wrist camera view (top) and front camera view (bottom). Answer the following question with one word. Based on the image, is the task success or failure?"
                        # question = "The robot's current task goal is to put the cup from the counter and place it into the sink. Answer the question with one word. Based on the last image, is the task success or failure?"
                        # print('Time taken for one traj :', time.time() - init_time)
                        # start_time = time.time()    
                        # print('question reverse 2 again', question)
                        yield f"{hdf5_path}-{traj_id}-{loop}", {
                            'images': pil_images,#f['data'][traj]['obs']['robot0_eye_in_hand_image'],#images,
                            'question': question,
                            'answer': answer,
                        }
                print('label count', label_count)
                    # print('Time taken for yield :', time.time() - start_time)   
def decode_images(example):
    """
    Decodes JPEG bytes back into PIL Images.
    
    Args:
        example (dict): A single example from the dataset.
    
    Returns:
        dict: Example with decoded images.
    """
    decoded_images = []
    for img_bytes in example['images_bytes']:
        pil_img = Image.open(io.BytesIO(img_bytes)).convert('RGB')
        decoded_images.append(pil_img)
    # example['images'] = decoded_images
    new_dict = {}
    new_dict['images'] = decoded_images
    print('Decoded images', new_dict['images'][0])
    # print('not decoded images', example['images_bytes'][0])
    # del example['images_bytes']  # Remove bytes to save memory
    return new_dict

class RobocasaDatacollector:
    def __init__(self, processor, data_config=None):
        self.processor = processor
        self.processor.tokenizer.padding_side = "right" # during training, one always uses padding on the right
    def __call__(self, samples):
        # text_begin = "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"
        # text_end = "{example['question']} <|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n{example['answer']}<|eot_id|>"
        dialog = []
        images = []
        for example in samples:
            length = len(example['images'])
            # breakpoint()
            # current_dialog = [ {"role": "system", "content": "You are a runtime montior to monitor the task progress of the robot. The images is the last observation of the robot execution for this task, composed of wrist camera view (top) and front camera view (bottom). Based on the image, summarize if the task is success or failure. You need to generate a one-word answer, either success or failure."}]

            current_dialog = [ {"role":"user","content":[{"type": "image"}]},
                        {"role":"assistant","content":[{"type": "text", "text": example['answer'].strip()}]}]
            ## for each image, add an image token
            for i in range(length-1):
                current_dialog[0]["content"].append({"type": "image"})
            current_dialog[0]["content"].append({"type": "text", "text": example['question'].strip()})
            dialog.append(current_dialog)
            images.append(example["images"])
        # breakpoint()
        batch = tokenize_dialogs(dialog, images, self.processor)
        return batch

class RobocasaEvalDatacollector:
    def __init__(self, processor, data_config=None):
        self.processor = processor
        self.processor.tokenizer.padding_side = "right" # during training, one always uses padding on the right
    def __call__(self, samples):
        dialog = []
        images = []
        answers = []
        for example in samples:
            length = len(example['images'])
            # current_dialog = [ {"role": "system", "content": ""}]
            
            current_dialog = [ {"role":"user","content":[{"type": "image"}]},
                    ]
            ## for each image, add an image token
            for i in range(length-1):
                current_dialog[0]["content"].append({"type": "image"})
            current_dialog[0]["content"].append({"type": "text", "text": example['question'].strip()})
            dialog.append(current_dialog)
            images.append(example["images"])
            answers.append(example['answer'])
        batch = tokenize_dialogs(dialog, images, self.processor, labels = answers)
        return batch
     
def get_custom_dataset(dataset_config, tokenizer, split, split_ratio=0.9):
    # load_dataset will return DatasetDict that contains all the data in the train set
    # if split == 'train':
    if split == 'test':
        split_path = os.path.join(dataset_config.data_path, f'{split}_relabel_new.hdf5')
    else: 
        split_path = os.path.join(dataset_config.data_path, f'{split}_relabel.hdf5')
    dataset = load_dataset(
        dataset_config.file,
        # data_dir=dataset_config.data_path,
        
        data_files={
            split: split_path,
            # 'validation': 'validation.h5',
            # 'test': 'eval.hdf5'
        },
        trust_remote_code=True,
        answer_type = dataset_config.answer_type
    )
    # dataset = dataset.map(decode_images, batched=False, remove_columns=["images_bytes"], num_proc=10)
    return dataset[split]
    # else:
    #     dataset = load_dataset(
    #         dataset_config.file,
    #         # data_dir=dataset_config.data_path,
    #         data_files={
    #             # 'train': 'train.hdf5',
    #             # 'validation': 'validation.h5',
    #             'test': os.path.join(dataset_config.data_path, 'test.hdf5')
    #         },
    #         trust_remote_code=True
    #     )
    #     # dataset = dataset.map(decode_images, batched=False, remove_columns=["images_bytes"], num_proc=10)
    #     return dataset['test']
    
def get_data_collator(processor, data_config =None):
    # return lambda x: process(x, processor)
    return RobocasaDatacollector(processor,data_config)

def get_eval_data_collator(processor, data_config = None):
    return RobocasaEvalDatacollector(processor, data_config)