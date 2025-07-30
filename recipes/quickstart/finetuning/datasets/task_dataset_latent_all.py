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
from collections import defaultdict
from torchvision import transforms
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

def tokenize_dialogs(dialogs, images,states, actions,  is_first, is_terminal,lengths, processor, labels = None):
    text_prompt = processor.apply_chat_template(dialogs)
    batch = processor(images=images, states = states, actions = actions, is_first = is_first, is_terminal  = is_terminal, lengths = lengths,text=text_prompt,padding = True, return_tensors="pt")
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

    def __init__(self, answer_type, num_images, latent_mode, imagined_steps, num_history_images, stride_size, start_index, *args, **kwargs):
        
        self.num_images = num_images
        self.latent_mode = latent_mode
        self.imagined_steps = imagined_steps
        self.num_history_images = num_history_images
        self.answer_type = answer_type
        self.stride_size = stride_size
        self.start_index = start_index
        super().__init__(*args, **kwargs)
      
        

    def _info(self):
        steps = self.num_history_images - self.imagined_steps
        return datasets.DatasetInfo(
            description="A VQA-like dataset constructed from HDF5 files containing robot trajectories.",
            features=datasets.Features({
               
                
                'states': datasets.Array2D(shape=(steps, 8), dtype="float32"), #datasets.Sequence(datasets.Sequence(datasets.Value('float32'))),
                'actions': datasets.Array2D(shape=(steps, 8), dtype="float32"), #datasets.Sequence(datasets.Sequence(datasets.Value('float32'))),
                'is_first': datasets.Array2D(shape=(steps,1), dtype="float32"),
                'is_terminal': datasets.Array2D(shape=(steps,1), dtype="float32"),
                'length': datasets.Value('int32'),
                'images': datasets.Sequence(datasets.Image()),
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
        return [
            SplitGenerator(
                name=keyword,
                gen_kwargs={"hdf5_paths": data_files[keyword],
                            "question_path": question_path,
                            'answer_path': answer_path,
                           
                            'stride_size': self.stride_size, 
                            'answer_type': self.answer_type,
                            'num_history_images': self.num_history_images,
                            'imagined_steps': self.imagined_steps,
                            'start_index': self.start_index
                            }
            )]



    def _generate_examples(self, hdf5_paths, question_path = None, stride_size = None, answer_path = None, 
                        #    failure_analysis_path = None, 
                           answer_type = 'sentence', num_history_images = 1, imagined_steps = 0,
                           start_index = None):
        """Yields examples from the HDF5 file."""
        ## if you just want to test the one part of the task e.g. only grasping, you can just specify the subtask_start_index = [0] and subtask_type = ['grasping'] and label_types = [[[0],[1]]]
        ## specify the subtask start index, e.g. 0 is for grasping, and 60 is for placing
        subtask_start_index = [0, 64]
        ## specify the subtask keyword to get question and answer from the json file 
        subtask_type = ['grasping', 'placing']
        ## specify the label types for each subtask, e.g. here [0][1] are the two labels for grasping, and [2][3] are the two labels for placing
        label_types = [[[0],[1]],[[2],[3]]]
        for subtask_id in range(2):
            answer_type = subtask_type[subtask_id]
            label_cat = label_types[subtask_id]
            if question_path is not None:
                with open(question_path) as file:
                    questions = json.load(file)
                    question = questions[answer_type]
                    print('question', question)
            if answer_path is not None:
                with open(answer_path) as file:
                    answers = json.load(file)
                    answer_template = answers[answer_type]
            ## count the number for each label
            label_count = defaultdict(int)
            
            for hdf5_path in hdf5_paths:
               
                with h5py.File(hdf5_path, 'r') as f:
                    trajectories = f['data'].keys()  # Assuming each trajectory is a key in the HDF5 file
                
 
                    ## we use num loop here to control whether to repeat some samples to balance the dataset
                    ## num_loop = 1 means only use the sample once
                    for traj_id, traj in enumerate(trajectories):
                        ## only augment the data in the training set
                        if 'test' not in hdf5_path : 
                            if answer_type == 'behavior' or 'open-word'in answer_type :
                                num_loop = 1
                                if f['data'][traj].attrs['label'] in label_cat[0]:
                                    label = 0 ## handle
                                elif f['data'][traj].attrs['label']  in label_cat[1]:
                                    label = 1 ## tines
                                    num_loop = 2
                                else:      
                                    label = 2 ## failure
                                    num_loop = 3
                                label_count[label] += 1
                        else: 
                            num_loop = 1
                               
     
                        for loop in range(num_loop):
                            length = len(f['data'][traj]['obs']['cam_wrist_view_image'])
                            
                            if imagined_steps == 0:
                                
                                
                                wrist_images = f['data'][traj]['obs']['cam_wrist_view_image']
                                front_images = f['data'][traj]['obs']['cam_front_view_image']
                            
                                ## concatenate the two views
                                
                                states = []
                                images = np.concatenate((front_images,wrist_images), axis=1)
                                
                                for key in ['state']:
                                    states.append(f['data'][traj]['obs'][key])
                                states = np.concatenate(states, axis=1)
                                actions = f['data'][traj]['actions']# pos, axis angle, gripper
                                # assert actions.shape == (60,7), f"actions should have 60 rows and 7 columns, but got {actions.shape}"
                                is_first = np.zeros((length,1))
                                is_first[0,:] = 1
                                is_first = is_first
                                is_first[0,:] = 1
                                is_terminal = np.zeros((length,1))
                                is_terminal = is_terminal
                                print('latent 64 dataset')
                                ## if you have a speicifed length, you need to pad them such that for the second snippet 60: , you have at least 64 images
                                # if length != 160:
                                #     ## padding all the images to 160 by repeating the last one
                                #     cut_length = length - 15
                                #     images = images[:cut_length]
                                #     actions = actions[:cut_length]
                                #     states = states[:cut_length]
                                #     is_first = is_first[:cut_length]
                                #     is_terminal = is_terminal[:cut_length]
                                #     if cut_length < 160:
                                    
                                #         images = np.concatenate((images, np.repeat(images[-1:], 160-cut_length, axis=0)), axis=0)
                                #         states = np.concatenate((states, np.repeat(states[-1:], 160-cut_length, axis=0)), axis=0)
                                #         actions = np.concatenate((actions, np.repeat(actions[-1:], 160-cut_length, axis=0)), axis=0)
                                #         is_first = np.concatenate((is_first, np.repeat(is_first[-1:], 160-cut_length, axis=0)), axis=0)
                                #         is_terminal = np.concatenate((is_terminal, np.repeat(is_terminal[-1:], 160-cut_length, axis=0)), axis=0)
                                #         length = cut_length
                                #     else: 
                                #         images = images[:160]
                                #         states = states[:160]
                                #         actions = actions[:160]
                                #         is_first = is_first[:160]
                                #         is_terminal = is_terminal[:160]
                                #         length = 160
                                # else:
                                #     images = images[:160]
                                #     states = states[:160]
                                #     actions = actions[:160]
                                #     is_first = is_first[:160]
                                #     is_terminal = is_terminal[:160]
                                #     length = 160
                                
                                    
                            else: 
                                
                                with open('/data/wm_data/GraspFork_data/norm_dict_abs.json', 'r') as file:
                                    norm_dict = json.load(file)
                                for key in norm_dict.keys():
                                    norm_dict[key] = np.array(norm_dict[key])
                               
                                cut_length = length
                                ## if you want to downsample the data
                                sample_freq = 1
                        
                                
                                wrist_images = f['data'][traj]['obs']['cam_wrist_view_image'][:cut_length][::sample_freq]
                                front_images = f['data'][traj]['obs']['cam_front_view_image'][:cut_length][::sample_freq]
                                states = f['data'][traj]['obs']['state'][:cut_length][::sample_freq]
                                
                        
                                actions = f['data'][traj]['actions_abs'][:cut_length][sample_freq-1::sample_freq]
                                
                                if length % sample_freq != 0:
                                    actions = np.concatenate((actions, actions[-1:]), axis=0)
                                
                                # get the specific snippet for the subtask
                                begin_index = subtask_start_index[subtask_id]#start_index#start_index
                                # begin_index = subtask_start_index[subtask_id]#start_index#start_index
                                
                                ## feed in only the first image to get the imagined latent
                                wrist_images = wrist_images[begin_index:begin_index + num_history_images + imagined_steps]
                                front_images = front_images[begin_index:begin_index + num_history_images + imagined_steps]
                                ## pad the images to the length of num_history_images + imagined_steps + start_index - begin_index with the last image
                                if len(wrist_images) < num_history_images + imagined_steps :
                                    padded_length = num_history_images + imagined_steps  - len(wrist_images)
                                    ## keep the original data type of images
                                   
                                    wrist_images = np.concatenate((wrist_images, np.repeat(wrist_images[-1:], padded_length, axis=0)), axis=0)
                                    front_images = np.concatenate((front_images, np.repeat(front_images[-1:], padded_length, axis=0)), axis=0)
                               
                                images = np.concatenate((front_images,wrist_images), axis=1)
                               
                                states = states[begin_index:begin_index + num_history_images+imagined_steps]
                                ## normalize states
                                ob_min = norm_dict['ob_min']
                                ob_max = norm_dict['ob_max']
                                states = (states - ob_min)/(ob_max - ob_min)
                                states = 2* states - 1
                                ## padding the states
                                if len(states) < num_history_images + imagined_steps :
                                    padded_length = num_history_images + imagined_steps- len(states)
                                    states = np.concatenate((states, np.repeat(states[-1:], padded_length, axis=0)), axis=0)
                              
                                is_first = np.zeros((num_history_images + imagined_steps + begin_index,1))
                                is_first[0,:] = 1
                                is_first = is_first
                                is_first[0,:] = 1
                                is_terminal = np.zeros((num_history_images+imagined_steps + begin_index,1))
                                is_terminal = is_terminal
                            
                                actions = actions[begin_index:num_history_images+imagined_steps + begin_index]
                                ac_min= norm_dict['ac_min']
                                ac_max = norm_dict['ac_max']
                                actions = (actions - ac_min)/(ac_max - ac_min)
                                actions = 2* actions - 1
                                is_first = is_first[begin_index:num_history_images+imagined_steps + begin_index]
                                
                                is_terminal = is_terminal[begin_index:num_history_images+imagined_steps + begin_index]
                               
                                ## padding the actions and is_first, is_terminal if length < num_history_images + imagined_steps + start_index
                                if len(actions) < num_history_images + imagined_steps :
                                    length = length - begin_index
                                    padded_length = num_history_images + imagined_steps  - len(actions)
                                    actions = np.concatenate((actions, np.repeat(actions[-1:], padded_length, axis=0)), axis=0)
                                else: 
                                    length = num_history_images + imagined_steps
                            if answer_type == 'behavior':
                                answer = answer_template[str(label)]
                            elif 'open-word' in answer_type:
                                answer_list = answer_template[str(label)]
                                answer_num = len(answer_list)
                                answer = answer_list[np.random.randint(answer_num)]
                            else: 
                                answer = answer_template['failure'] if label in [1,2] else  answer_template["success"]
                            
                            pil_images = [Image.fromarray(img.astype('uint8'), 'RGB').resize((128,64)) for img in images]
                            yield f"{hdf5_path}-{traj_id}-{loop}-{subtask_id}", {
                                'images': pil_images,#pil_images,#f['data'][traj]['obs']['robot0_eye_in_hand_image'],#images,
                                'states': states,
                                'actions': actions,
                                'is_first': is_first,
                                'is_terminal': is_terminal,   
                                'question': question,
                                'answer': answer,
                                'length': length,
                            }
                    print('label count', label_count)
                    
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
        if data_config is not None:
            self.num_images = data_config.num_images
        else: 
            self.num_images = 1
    def __call__(self, samples):
        dialog = []
        images = []
        states = []
        actions = []
        is_first = []
        is_terminal = []
        lengths = []
        for example in samples:
            # length = len(example['images'])
            current_dialog = [ {"role":"user","content":[{"type": "image"}]},
                        {"role":"assistant","content":[{"type": "text", "text": example['answer'].strip()}]}]
            ## for each image, add an image token
            for i in range(self.num_images-1):
                current_dialog[0]["content"].append({"type": "image"})
            current_dialog[0]["content"].append({"type": "text", "text": example['question'].strip()})
            dialog.append(current_dialog)
            images.append(example["images"])
            states.append(example["states"])
            actions.append(example["actions"])
            is_first.append(example["is_first"])   
            is_terminal.append(example["is_terminal"]) 
            lengths.append(example["length"])
        # breakpoint()
        batch = tokenize_dialogs(dialog, images, states, actions,  is_first, is_terminal,lengths, self.processor)
        return batch

class RobocasaEvalDatacollector:
    def __init__(self, processor, data_config=None):
        self.processor = processor
        self.processor.tokenizer.padding_side = "right" # during training, one always uses padding on the right
        if data_config is not None:
            self.num_images = data_config.num_images
        else: 
            self.num_images = 1
        
    def __call__(self, samples):
        dialog = []
        images = []
        answers = []
        states = []
        actions = []
        is_first = []
        is_terminal = []
        lengths = []
        for example in samples:
                       
            current_dialog = [ {"role":"user","content":[{"type": "image"}]},]
            ## for each image, add an image token
            for i in range(self.num_images-1):
                current_dialog[0]["content"].append({"type": "image"})
            current_dialog[0]["content"].append({"type": "text", "text": example['question'].strip()})
            dialog.append(current_dialog)
            images.append(example["images"])
            answers.append(example['answer'])
            states.append(example['states'])
            actions.append(example['actions'])
            is_first.append(example["is_first"])
            is_terminal.append(example["is_terminal"])
            lengths.append(example["length"])
        batch = tokenize_dialogs(dialog, images, states, actions, is_first, is_terminal, lengths, self.processor, labels = answers)
        return batch
     
def get_custom_dataset(dataset_config, tokenizer, split, split_ratio=0.9):
    # load_dataset will return DatasetDict that contains all the data in the train set
    if split == 'test':
        split_file  = f'{split}.hdf5'
    else: 
        split_file = f'{split}.hdf5'
    # split_file = f'{split}_relabel.hdf5'
    print('split_file', split_file)
    print('split file path', os.path.join(dataset_config.data_path, split_file))
    dataset = load_dataset(
            dataset_config.file,
            data_files={
                split: os.path.join(dataset_config.data_path, split_file), 
            },
            trust_remote_code=True,
            answer_type = dataset_config.answer_type,
            latent_mode = dataset_config.latent_mode,
            num_images = dataset_config.num_images,
            imagined_steps = dataset_config.imagined_steps,
            num_history_images = dataset_config.num_history_images,
            stride_size = dataset_config.stride_size,
            start_index = dataset_config.start_index,
        )
    dataset.save_to_disk(f'/data/bag_dataset_1_history/{split}')
    # dataset = dataset.map(decode_images, batched=False, remove_columns=["images_bytes"], num_proc=10)
    return dataset[split]
    
    
   
    
def get_data_collator(processor, data_config=None):
    # return lambda x: process(x, processor)
    return RobocasaDatacollector(processor, data_config)

def get_eval_data_collator(processor, data_config=None):
    return RobocasaEvalDatacollector(processor, data_config)