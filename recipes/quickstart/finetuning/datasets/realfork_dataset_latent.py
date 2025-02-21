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
# def compute_metrics(eval_pred):
#     """
#     Compute evaluation metrics for VQA generation task.

#     Args:
#         eval_pred: A tuple containing (predictions, labels)
#             - predictions: Generated token IDs from the model
#             - labels: True token IDs

#     Returns:
#         A dictionary with metric names as keys and metric values as values.
#     """
#     decoded_preds, decoded_labels= eval_pred


#     # Convert to lowercase for case-insensitive comparison
#     decoded_preds = [pred.lower() for pred in decoded_preds]
#     decoded_labels = [label.lower() for label in decoded_labels]

#     # Calculate accuracy: exact match
#     accuracy = accuracy_score(decoded_labels, decoded_preds)

#     # For binary metrics, map to binary labels
#     label_mapping = {"failure": 0, "success": 1}
#     binary_preds = [label_mapping.get(pred, -1) for pred in decoded_preds]
#     binary_labels = [label_mapping.get(label, -1) for label in decoded_labels]

#     # Remove instances where prediction is invalid (-1)
#     valid_indices = [i for i, pred in enumerate(binary_preds) if pred != -1]
#     binary_preds = [binary_preds[i] for i in valid_indices]
#     binary_labels = [binary_labels[i] for i in valid_indices]

#     precision, recall, f1, _ = precision_recall_fscore_support(
#         binary_labels, binary_preds, average='binary', pos_label=1
#     )

#     return {
#         'accuracy': accuracy,
#         'precision': precision,
#         'recall': recall,
#         'f1': f1,
#     }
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
                        #    failure_analysis_path = None, 
                           answer_type = 'sentence', num_history_images = 1, imagined_steps = 0,
                           start_index = None):
        """Yields examples from the HDF5 file."""
        if question_path is not None:
            with open(question_path) as file:
                questions = json.load(file)
                question = questions[answer_type]
                print('question', question)
        if answer_path is not None:
            with open(answer_path) as file:
                answers = json.load(file)
                answer_template = answers[answer_type]
        # resize_transform = transforms.Resize((128, 64))
        # if failure_analysis_path is not None:
        #     with open(failure_analysis_path) as file:
        #         failure_analysis = json.load(file)
        #         failure_analysis_template = failure_analysis
        label_count = {0:0, 1:0, 2:0, 3:0, 4:0, 5:0, 6:0, 7:0}
        
        for hdf5_path in hdf5_paths:
            # init_time = time.time()
            with h5py.File(hdf5_path, 'r') as f:
                trajectories = f['data'].keys()  # Assuming each trajectory is a key
                # trajectories = list(trajectories)[:10]
                # data = f['data']
                label_ids = {0:[], 1:[], 2:[], 3:[], 4:[], 5:[], 6:[], 7:[]}
                for traj in trajectories:
                    label_ids[f['data'][traj].attrs['label']].append(traj)
                ## 
                length_list = [len(label_list) for label_list in label_ids.values()]
                max_len = max(length_list)
                repeated_labels = {0:[], 1:[], 2:[], 3:[], 4:[], 5:[], 6:[], 7:[]}
                # for id in label_ids.keys():
                #     if length_list[id]!= max_len:
                #         repeated_labels[id] = np.random.choice(label_ids[id], max_len - length_list[id], replace=False)
                for traj_id, traj in enumerate(trajectories):
                    if traj_id in [4,12, 15,20, 22, 31] and 'test' in hdf5_path:
                        continue
                    if answer_type == 'behavior' or 'open-word'in answer_type or answer_type == 'snippet':
                        # if f['data'][traj].attrs['label'] < 3:
                        #     label = f['data'][traj].attrs['label']  # 0 or 1
                        # else: 
                        #     label = 0
                        ## for grasping fork 
                        loop = 0
                        num_loop = 1
                        if f['data'][traj].attrs['label']  in [0, 2, 5, 7]:
                        # if f['data'][traj].attrs['label'] in [0,1, 2, 3]:
                            label = 0 ## handle
                        elif f['data'][traj].attrs['label']  in [1, 3, 6]: #[1, 3, 6]:
                        # elif f['data'][traj].attrs['label']  in [4, 5, 6, 7]: #[1, 3, 6]:
                            label = 1 ## tines
                            num_loop = 2
                        else:
                            label = 2 ## failure
                            
                            num_loop = 3
                        label_count[label] += 1
                        if answer_type == 'snippet':
                            if label == 0 and 'test' not in hdf5_path:
                                # num_loop = 3 # 4
                                if np.random.uniform(0,1) < 0.34:
                                    num_loop = 1#2#2
                                else: 
                                    num_loop = 1
                        else: 
                            if 'test' not in hdf5_path:
                                if traj in repeated_labels[label]:
                                    num_loop = 2
                            else: 
                                num_loop = 1
                            # if label == 2 and 'test' not in hdf5_path:
                            #     if np.random.uniform(0,1) < 0.3:
                            #         num_loop = 2
                            #     else: 
                            #         num_loop = 1
                            # elif label == 1 and 'test' not in hdf5_path:
                            #     # if np.random.uniform(0,1) < 0.49:
                            #     # num_loop = 2
                            # else: 
                            #     num_loop = 1
                            
                            
                                
                    else: 
                        label = f['data'][traj].attrs['label']
                        num_loop = 1
                        loop = 0  
                    for loop in range(num_loop):
                        # if traj not in failure_analysis_template.keys():
                        #     # skip the success traj and only train with failure traj
                        #     continue
                        length = len(f['data'][traj]['obs']['cam_wrist_view_image'])
                        # print('length', length)
                        
                        # if traj in failure_analysis_template.keys():
                        #     failure_frame_id = failure_analysis_template[traj]['frame_id']
                        # else: 
                        #     failure_frame_id = length
                        # if stride_size is not None:
                            # assert stride_size == num_history_images + imagined_steps, f"{stride_size} should be equal to {num_history_images} + {imagined_steps}" 
                        
                        ## two modes of generating the dataset
                        ## one is to 
                        ## two views of the same trajectory
                        ## get the end_stride as the largest multiple of stride_size that is less than length
                        if imagined_steps == 0:
                            ## feed in all the images to get the latent and only subsample 16 latent to feed in the vlm
                            
                        # end_stride = length - length%stride_size -stride_size +1 if stride_size is not None else 1
                        # end_stride = length - stride_size +1 if stride_size is not None else 1
                        # for i in range(0, end_stride, stride_size):
                        ## only get the last stride in the length
                        # for i in range(length - stride_size, length-stride_size+1, stride_size):
                            # print('length', length)
                            # if stride_size is None:
                                # if imagined_steps  == 0:
                                    # stop_index = None
                                # else: 
                                    # stop_index = -imagined_steps
                                # start_index = -num_history_images
                            # else: 
                                # start_index = i 
                                # stop_index = i + num_history_images
                            # print('start_index, end_index', start_index, stop_index)
                            
                            wrist_images = f['data'][traj]['obs']['cam_wrist_view_image']
                            front_images = f['data'][traj]['obs']['cam_front_view_image']
                        
                            ## concatenate the two views
                            # start_time = time.time()
                            # images = wrist_images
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
                            # images = images[-30:-29]
                            # states = states[-30:-29]
                            # actions = actions[-30:-29]
                            # is_first = is_first[-30:-29]
                            # is_terminal = is_terminal[-30:-29]
                            # length = 1
                            if length != 160:
                                ## padding all the images to 160 by repeating the last one
                                cut_length = length - 15
                                images = images[:cut_length]
                                actions = actions[:cut_length]
                                states = states[:cut_length]
                                is_first = is_first[:cut_length]
                                is_terminal = is_terminal[:cut_length]
                                if cut_length < 160:
                                
                                    images = np.concatenate((images, np.repeat(images[-1:], 160-cut_length, axis=0)), axis=0)
                                    states = np.concatenate((states, np.repeat(states[-1:], 160-cut_length, axis=0)), axis=0)
                                    actions = np.concatenate((actions, np.repeat(actions[-1:], 160-cut_length, axis=0)), axis=0)
                                    is_first = np.concatenate((is_first, np.repeat(is_first[-1:], 160-cut_length, axis=0)), axis=0)
                                    is_terminal = np.concatenate((is_terminal, np.repeat(is_terminal[-1:], 160-cut_length, axis=0)), axis=0)
                                    length = cut_length
                                else: 
                                    images = images[:160]
                                    states = states[:160]
                                    actions = actions[:160]
                                    is_first = is_first[:160]
                                    is_terminal = is_terminal[:160]
                                    length = 160
                            else:
                                images = images[:160]
                                states = states[:160]
                                actions = actions[:160]
                                is_first = is_first[:160]
                                is_terminal = is_terminal[:160]
                                length = 160
                            
                                
                        else: 
                            # print('length', length)
                            with open('/data/wm_data/GraspFork_data/norm_dict_abs.json', 'r') as file:
                                norm_dict = json.load(file)
                            for key in norm_dict.keys():
                                norm_dict[key] = np.array(norm_dict[key])
                            # if length != 160:
                                ## remove the last 15 images that contains the release of the grasp
                                # cut_length = length - 15
                            # else: 
                                # cut_length = length
                            cut_length = length
                            # label_count[label]+= 1
                            # 
                            # if length == 160:
                            #     ind_mark = 41
                            #     label_count[label]+= 1
                            # else: 
                            #     ind_mark = 0
                                # continue
                            ind_mark = 0
                            # cut_length = length
                            sample_freq = 1
                            # ind_mark = 0 #40
                            ## concatenate the first and then start from 41
                           
                            
                            wrist_images = f['data'][traj]['obs']['cam_wrist_view_image'][ind_mark:cut_length][::sample_freq]
                            front_images = f['data'][traj]['obs']['cam_front_view_image'][ind_mark:cut_length][::sample_freq]
                            states = f['data'][traj]['obs']['state'][ind_mark:cut_length][::sample_freq]
                            
                            if ind_mark != 0:
                                wrist_image0 = f['data'][traj]['obs']['cam_wrist_view_image'][0]
                                front_image0 = f['data'][traj]['obs']['cam_front_view_image'][0]
                                states0 = f['data'][traj]['obs']['state'][0]
                                wrist_images = np.concatenate((wrist_image0[np.newaxis], wrist_images), axis=0)
                                front_images = np.concatenate((front_image0[np.newaxis], front_images), axis=0)
                                states = np.concatenate((states0[np.newaxis], states), axis=0)
                                
                            # wrist_images 
                            # wrist_image0 = f['data'][traj]['obs']['cam_wrist_view_image'][0]
                            # front_image0 = f['data'][traj]['obs']['cam_front_view_image'][0]
                            # wrist_images = np.concatenate((wrist_image0[np.newaxis], wrist_images), axis=0)
                            # front_images = np.concatenate((front_image0[np.newaxis], front_images), axis=0)
                            ## get the [0, 40, ..., 159] images
                            # state0 = f['data'][traj]['obs']['state'][0]
                            # states = np.concatenate((state0[np.newaxis], states), axis=0)
                            actions = f['data'][traj]['actions_abs'][ind_mark:cut_length][sample_freq-1::sample_freq]
                            
                            if ind_mark != 0:
                                actions0 = f['data'][traj]['actions_abs'][ind_mark-1]
                                actions = np.concatenate((actions0[np.newaxis], actions), axis=0)
                            # action_last = f['data'][traj]['actions_abs'][39]
                            # actions = np.concatenate((action_last[np.newaxis], actions), axis=0)
                            
                            if length % sample_freq != 0:
                                actions = np.concatenate((actions, actions[-1:]), axis=0)
                            
                            # start_index = 0
                            begin_index = start_index#start_index
                            start_index_new = start_index
                            if cut_length < 100: 
                                
                                # start_index = start_index - 30
                                # begin_index = start_index-30
                                start_index_new = begin_index
                            ## feed in only the first image to get the imagined latent
                            wrist_images = wrist_images[begin_index:start_index_new + num_history_images + imagined_steps]
                            front_images = front_images[begin_index:start_index_new + num_history_images + imagined_steps]
                            ## pad the images to the length of num_history_images + imagined_steps + start_index - begin_index with the last image
                            if len(wrist_images) < num_history_images + imagined_steps + start_index_new - begin_index:
                                padded_length = num_history_images + imagined_steps + start_index_new - begin_index - len(wrist_images)
                                ## keep the original data type of images
                                print('cut_length', cut_length)
                                print('wrist images', wrist_images.shape)
                                print('begin_index', begin_index)
                                wrist_images = np.concatenate((wrist_images, np.repeat(wrist_images[-1:], padded_length, axis=0)), axis=0)
                                front_images = np.concatenate((front_images, np.repeat(front_images[-1:], padded_length, axis=0)), axis=0)
                                print('front images', front_images.shape)
                                print('wrist images', wrist_images.shape)
                            # wrist_images = f['data'][traj]['obs']['cam_wrist_view_image'][begin_index:start_index + num_history_images]
                            # front_images = f['data'][traj]['obs']['cam_front_view_image'][begin_index:start_index + num_history_images]
                            
                            # states = []
                            images = np.concatenate((front_images,wrist_images), axis=1)
                            # for key in ['state']:
                                # states.append(f['data'][traj]['obs'][key][begin_index:start_index + num_history_images])
                                # states.append(f['data'][traj]['obs'][key][begin_index:start_index + num_history_images+imagined_steps])
                            states = states[begin_index:start_index_new + num_history_images+imagined_steps]
                            ## normalize states
                            ob_min = norm_dict['ob_min']
                            ob_max = norm_dict['ob_max']
                            states = (states - ob_min)/(ob_max - ob_min)
                            states = 2* states - 1
                            ## padding the states
                            if len(states) < num_history_images + imagined_steps + start_index_new - begin_index:
                                padded_length = num_history_images + imagined_steps + start_index_new - begin_index - len(states)
                                states = np.concatenate((states, np.repeat(states[-1:], padded_length, axis=0)), axis=0)
                            # states = np.concatenate(states, axis=1)
                            # actions = actions[:start_index + num_history_images+imagined_steps]# pos, axis angle, gripper
                            # print('actions', actions.shape)
                            # assert actions.shape == (60,7), f"actions should have 60 rows and 7 columns, but got {actions.shape}"
                            is_first = np.zeros((num_history_images + imagined_steps + start_index_new,1))
                            is_first[0,:] = 1
                            is_first = is_first
                            is_first[0,:] = 1
                            is_terminal = np.zeros((num_history_images+imagined_steps + start_index_new,1))
                            is_terminal = is_terminal
                            # breakpoint()
                            ## pad the actions and is_first, is_terminal to 120
                            # if length != 160: ## e.g. 120
                            #     cut_length = length -15 #-begin_index#- start_index
                            #     actions = actions[begin_index:cut_length]
                            #     is_first = is_first[begin_index:cut_length]
                            #     is_terminal = is_terminal[begin_index:cut_length]
                            #     ## if begin_index = 0, then cut_length - begin index < num_history_images + imagined_steps + start_index
                            #     ## if begin_index = start_index, then cut_length - begin_index < num_history_images + imagined_steps
                            #     if cut_length -begin_index< num_history_images+imagined_steps + (begin_index==0)*start_index :
                            #         padded_length = num_history_images + imagined_steps + (begin_index==0) * start_index - (cut_length - begin_index)
                            #         actions = np.concatenate((actions, np.repeat(actions[-1:], padded_length, axis=0)), axis=0)
                            #         is_first = np.concatenate((is_first, np.repeat(is_first[-1:], padded_length, axis=0)), axis=0)
                            #         is_terminal = np.concatenate((is_terminal, np.repeat(is_terminal[-1:], padded_length, axis=0)), axis=0)
                            #         length = cut_length -start_index
                            #         # assert actions.shape[0] == 64, f"actions should have 64 rows, but got {actions.shape[0]}, traj_id: {traj}"
                            #         # assert actions[start_index:cut_length].shape[0] == length, f"actions should have {length} rows, but got {actions[start_index +num_history_images:cut_length].shape[0]}, traj_id: {traj}"
                            #     else:
                            #         actions = actions[:num_history_images+imagined_steps + (begin_index==0) * start_index]
                            #         is_first = is_first[:num_history_images+imagined_steps + (begin_index==0) * start_index]
                            #         is_terminal = is_terminal[:num_history_images+imagined_steps + (begin_index==0) * start_index]
                            #         length = imagined_steps + num_history_images
                            # else: 
                            actions = actions[begin_index:num_history_images+imagined_steps + start_index_new]
                            ac_min= norm_dict['ac_min']
                            ac_max = norm_dict['ac_max']
                            actions = (actions - ac_min)/(ac_max - ac_min)
                            actions = 2* actions - 1
                            is_first = is_first[begin_index:num_history_images+imagined_steps + start_index_new]
                            # is_first[0,:] = 1
                            is_terminal = is_terminal[begin_index:num_history_images+imagined_steps + start_index_new]
                            # length = num_history_images + imagined_steps
                            ## padding the actions and is_first, is_terminal if length < num_history_images + imagined_steps + start_index
                            if len(actions) < num_history_images + imagined_steps + start_index_new - begin_index:
                                length = length - start_index_new
                                padded_length = num_history_images + imagined_steps + start_index_new - begin_index - len(actions)
                                actions = np.concatenate((actions, np.repeat(actions[-1:], padded_length, axis=0)), axis=0)
                            else: 
                                length = num_history_images + imagined_steps
                            print('length', length)
                                # is_first = np.concatenate((is_first, np.repeat(is_first[-1:], padded_length, axis=0)), axis=0)
                                # is_terminal = np.concatenate((is_terminal, np.repeat(is_terminal[-1:], padded_length, axis=0)), axis=0)
                            # assert images.shape[0] == 139, f"images should have 139 rows, but got {images.shape[0]}, traj_id: {traj}"
                            # assert is_first.shape[0] == 139, f"is_first should have 139 rows, but got {is_first.shape[0]}, traj_id: {traj}"
                            # assert is_terminal.shape[0] == 139, f"is_terminal should have 139 rows, but got {is_terminal.shape[0]}, traj_id: {traj}"
                            # assert states.shape[0] == 139, f"states should have 139 rows, but got {states.shape[0]}, traj_id: {traj}"
                            # assert actions.shape[0] == 139, f"actions should have 139 rows, but got {actions.shape[0]}, traj_id: {traj}"
                            
                            # length = imagined_steps + num_history_images
                        # assert actions.shape[0] == 64, f"actions should have 64 rows, but got {actions.shape[0]}, traj_id: {traj}"

                        # assert actions.shape[0] == num_history_images + imagined_steps + start_index, f"actions should have {num_history_images + imagined_steps + start_index} rows, but got {actions.shape[0]}, traj_id: {traj}"
                            ## replace the question token with the actual number
                            # question = question.replace('START', str(start_index))
                            # question = question.replace('STOP', str(stop_index))
                            # print(question)
                                
                            # print('Time taken for concatenation :', time.time() - start_time)
                            # images = f[traj]['images'][:]  # Shape: (1500, H, W, C)
                            # actions = f[traj]['actions'][:]  # Not used in VQA
                            # robot_states = f[traj]['robot_states'][:]  # Not used in VQA
                        
                        

                            # Convert label to 'A' or 'B'
                            # answer = 'Failure' if label == 0 else 'Success'
                        
                            # answer = answer_template['failure'] if label == 0 else  answer_template["success"]
                            # if stride_size is not None:
                                # if start_index< failure_frame_id and stop_index > failure_frame_id:
                                # if stop_index-1 >= failure_frame_id:
                                    # answer = answer_template['failure']
                                # else: 
                                    # answer = answer_template["success"]
                            # else: 
                        if answer_type == 'behavior':
                            answer = answer_template[str(label)]
                        elif 'open-word' in answer_type:
                            answer_list = answer_template[str(label)]
                            answer_num = len(answer_list)
                            answer = answer_list[np.random.randint(answer_num)]
                        else: 
                            answer = answer_template['failure'] if label in [1,2] else  answer_template["success"]
                        
                        # imageio.imsave(f'test_{self.index}.png', images[0])
                        # self.index += 1
                        # Convert numpy images to PIL Images
                        #.resize((128, 64)
                        pil_images = [Image.fromarray(img.astype('uint8'), 'RGB').resize((128,64)) for img in images]
                        # pil_images = convert_images_to_bytes_parallel(images)
                        # pil_images = Image.open('/home/yilin/Projects/failure_detection/vlm/success_exp_traj_100.gif')
                        # pil_images = convert_images_in_batches(images)
                        # print('Time taken for pil :', time.time() - start_time)
                        # question = "You are a runtime montior to evaluate the task completion of the robot. The robot's current task goal is to put the cup from the counter and place it into the sink. The images is the last observation of the robot execution for this task, composed of wrist camera view (top) and front camera view (bottom). Answer the following question with one word. Based on the image, is the task success or failure?"
                        # question = "The robot's current task goal is to put the cup from the counter and place it into the sink. Answer the question with one word. Based on the last image, is the task success or failure?"
                        # print('Time taken for one traj :', time.time() - init_time)
                        # start_time = time.time() 
                        yield f"{hdf5_path}-{traj_id}-{loop}", {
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
        split_file  = f'{split}.hdf5'
    else: 
        split_file = f'{split}.hdf5'
    # split_file = f'{split}_relabel.hdf5'
    print('split_file', split_file)
    print('split file path', os.path.join(dataset_config.data_path, split_file))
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
    dataset.save_to_disk(f'/data/bag_dataset_1_history/{split}')
    # dataset = dataset.map(decode_images, batched=False, remove_columns=["images_bytes"], num_proc=10)
    return dataset[split]
    
    
   
    
def get_data_collator(processor, data_config=None):
    # return lambda x: process(x, processor)
    return RobocasaDatacollector(processor, data_config)

def get_eval_data_collator(processor, data_config=None):
    return RobocasaEvalDatacollector(processor, data_config)