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
                # 'images_bytes': datasets.Sequence(datasets.Value("binary")),#datasets.Sequence(datasets.Image()),  # Sequence of images
                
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
        # failure_analysis_path = os.path.join("/".join(path),f'{keyword}_failure_analysis.json')
        return [
            SplitGenerator(
                name=keyword,
                gen_kwargs={"hdf5_paths": data_files[keyword],
                            "question_path": question_path,
                            'answer_path': answer_path,
                            # 'failure_analysis_path': failure_analysis_path,
                            'stride_size': self.stride_size, 
                            'answer_type': self.answer_type,
                            'num_history_images': self.num_history_images,
                            'imagined_steps': self.imagined_steps,
                            'start_index': self.start_index
                            }
            )]



    def _generate_examples(self, hdf5_paths, question_path = None, stride_size = None, answer_path = None, 
                           answer_type = 'sentence', num_history_images = 1, imagined_steps = 0,
                           start_index = None):
        """Yields examples from the HDF5 file."""
        if question_path is not None:
            with open(question_path) as file:
                questions = json.load(file)
                question = questions[answer_type]
        if answer_path is not None:
            with open(answer_path) as file:
                answers = json.load(file)
                answer_template = answers[answer_type]
        
        for hdf5_path in hdf5_paths:
            with h5py.File(hdf5_path, 'r') as f:
                trajectories = f['data'].keys()  # Assuming each trajectory is a key
                
                for traj_id, traj in enumerate(trajectories):
                    if answer_type == 'open-word':
                        if f['data'][traj].attrs['label'] < 3:
                            label = f['data'][traj].attrs['label']  # 0 or 1
                        else: 
                            label = 0
                        num_loop = 1
                        ## the failure data is less than the other two modes, so we augment the failure data by 3 times
                        if label == 2 and 'test' not in hdf5_path:
                            num_loop = 3 # 4
                  
                    
                    for loop in range(num_loop):
                       
                        length = len(f['data'][traj]['obs']['cam_wrist_view_image'])
                        
                        ## hdf5 file path folder + norm_dict_abs.json
                        norm_dict_path = os.path.join(os.path.dirname(hdf5_path), 'norm_dict_abs.json')
                        with open(norm_dict_path, 'r') as file:
                            norm_dict = json.load(file)
                        for key in norm_dict.keys():
                            norm_dict[key] = np.array(norm_dict[key])
                        if length != 160:
                            ## remove the last 15 images that contains the release of the grasp
                            cut_length = length - 15
                        else: 
                            cut_length = length
                        # cut_length = length
                        sample_freq = 1
                        ind_mark = 0 #40
                        wrist_images = f['data'][traj]['obs']['cam_wrist_view_image'][ind_mark:cut_length][::sample_freq]
                        front_images = f['data'][traj]['obs']['cam_front_view_image'][ind_mark:cut_length][::sample_freq]
                        states = f['data'][traj]['obs']['state'][ind_mark:cut_length][::sample_freq]

                        length = cut_length
                        actions = f['data'][traj]['actions_abs'][ind_mark:cut_length][sample_freq-1::sample_freq]
                        
                        if length % sample_freq != 0:
                            actions = np.concatenate((actions, actions[-1:]), axis=0)
                        ## here we are only feeding the sequence from the start_index because the initial steps are moving only very little and we are using absolute position so we can skip the intermediate steps
                        begin_index = start_index
                        ## feed in only the first image to get the imagined latent
                        wrist_images = wrist_images[begin_index:start_index + num_history_images + imagined_steps]
                        front_images = front_images[begin_index:start_index + num_history_images + imagined_steps]
                        ## pad the images to the length of num_history_images + imagined_steps + start_index - begin_index with the last image
                        if len(wrist_images) < num_history_images + imagined_steps + start_index - begin_index:
                            padded_length = num_history_images + imagined_steps + start_index - begin_index - len(wrist_images)
                            wrist_images = np.concatenate((wrist_images, np.repeat(wrist_images[-1:], padded_length, axis=0)), axis=0)
                            front_images = np.concatenate((front_images, np.repeat(front_images[-1:], padded_length, axis=0)), axis=0)
                        
                        images = np.concatenate((front_images,wrist_images), axis=1)
                       
                        states = states[begin_index:start_index + num_history_images+imagined_steps]
                        ## normalize states
                        ob_min = norm_dict['ob_min']
                        ob_max = norm_dict['ob_max']
                        states = (states - ob_min)/(ob_max - ob_min)
                        states = 2* states - 1
                        ## padding the states
                        if len(states) < num_history_images + imagined_steps + start_index - begin_index:
                            padded_length = num_history_images + imagined_steps + start_index - begin_index - len(states)
                            states = np.concatenate((states, np.repeat(states[-1:], padded_length, axis=0)), axis=0)
                        
                        is_first = np.zeros((num_history_images + imagined_steps + start_index,1))
                        is_first[0,:] = 1
                        is_first = is_first
                        is_first[0,:] = 1
                        is_terminal = np.zeros((num_history_images+imagined_steps + start_index,1))
                        is_terminal = is_terminal
                        
                        actions = actions[begin_index:num_history_images+imagined_steps + start_index]
                        ac_min= norm_dict['ac_min']
                        ac_max = norm_dict['ac_max']
                        actions = (actions - ac_min)/(ac_max - ac_min)
                        actions = 2* actions - 1
                        is_first = is_first[begin_index:num_history_images+imagined_steps + start_index]
                        
                        is_terminal = is_terminal[begin_index:num_history_images+imagined_steps + start_index]
                        length = num_history_images + imagined_steps
                        ## padding the actions and is_first, is_terminal if length < num_history_images + imagined_steps + start_index
                        if len(actions) < num_history_images + imagined_steps + start_index - begin_index:
                            length = length - start_index
                            padded_length = num_history_images + imagined_steps + start_index - begin_index - len(actions)
                            actions = np.concatenate((actions, np.repeat(actions[-1:], padded_length, axis=0)), axis=0)
              
                            
                 
                       if answer_type == 'open-word':
                            answer_list = answer_template[str(label)]
                            answer_num = len(answer_list)
                            answer = answer_list[np.random.randint(answer_num)]
                        
                        
                        
                        pil_images = [Image.fromarray(img.astype('uint8'), 'RGB').resize((128,64)) for img in images]
                        
                        yield f"{hdf5_path}-{traj_id}-{loop}", {
                            'images': pil_images,
                            'states': states,
                            'actions': actions,
                            'is_first': is_first,
                            'is_terminal': is_terminal,   
                            'question': question,
                            'answer': answer,
                            'length': length,
                        }
                      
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
            # length = len(example['images'])            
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
        split_file  = f'{split}_relabel_30.hdf5'
    else: 
        split_file = f'{split}_relabel.hdf5'
    dataset = load_dataset(
            dataset_config.file,
            data_files={
                split: os.path.join(dataset_config.data_path, split_file), ## cup_35_5.hdf5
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
   
    return dataset[split]
    
    
   
    
def get_data_collator(processor, data_config=None):
    return RobocasaDatacollector(processor, data_config)

def get_eval_data_collator(processor, data_config=None):
    return RobocasaEvalDatacollector(processor, data_config)