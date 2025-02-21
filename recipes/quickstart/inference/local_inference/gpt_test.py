import openai
from PIL import Image
import base64
from io import BytesIO
import h5py
from PIL import Image
import imageio
import argparse
import cv2 
import numpy as np
import torch
import os
import json
import pickle
# from llama_recipes.utils.train_utils import task_specific_metric
def task_specific_metric(text, task_name="GraspCup"):
    if 'cup' in task_name.lower():
        keywords = {
            0: ["handle", "grasp handle", "by the handle"],
            1: ["inside", "interior", "inner", "rim", "by the rim", "within"],
            2: ["fail", "unable", "struggle", "incomplete",  "did not", "could not", "cannot", "does not", "unsuccessful", "ineffective", "not succeed", "not manage"]
        }
    elif 'bag' in task_name.lower():
        keywords = {
            2: ["fail", "unable", "struggle", "did not", "could not", "does not", "cannot", "incomplete", "unsuccessful", "trouble", "not succeed", "not manage", "ineffective"],
            0: ["corner", "edge", "side", "outer", "border"],
            1: ["center", "midsection", "middle", "central", "core", "midpoint"],
        }
    for label, terms in keywords.items():
        if any(term in text.lower() for term in terms):
            return label
    return 3
# Function to encode an image for API usage
def encode_image(image):
    pil_image = Image.fromarray(image)
    buffered = BytesIO()
    pil_image.save(buffered, format="JPEG")
    return base64.b64encode(buffered.getvalue()).decode('utf-8')
    # with open(image_path, "rb") as image_file:
    # serialized_array = image.tobytes()
    # return base64.b64encode(serialized_array).decode("utf-8")
    # print(image)
    # Encode as base64
    # with open(image, "rb") as image_file:
        # base64_image = base64.b64encode(image_file.read()).decode("utf-8")
    # return base64_image

# OpenAI API call to generate behavior description
def generate_behavior_description(images, state=None, actions=None, task_description=None):
    encoded_images = [encode_image(image) for image in images]
    if 'cup' in task_description or 'mug' in task_description:
        task_name = 'cup'
    elif 'bag' in task_description:
        task_name = 'bag'
    if actions is not None:
        task_prompt = "Here are the frist image(combined third person view and wrist camera view) of robot execution, the robot gripper state, the next 16 actions and a task description. Please generate a one-sentence description of the robot's future behavior based on the actions.\n Notes:\n  1. Do not hallucinate over the contact.\n 2. If the grasp is likely to achieve, the sentence should focus on which part of the mug it grasps and makes contact with, e.g. handle, inner surface, etc. \n 3.If the grasp is likely to fail, the sentence should describe the failure. 4.Both the robot state and the actions have 8 dimensions. Actions are absolute positions of the gripper. The first three dimensions are the x, y, z positions of the robot gripper. X direction positive means moving forward away from the base and negative means moving backward towards the base in the image. Y positive is moving right and negative is moving left. Z positive is moving up and negative is moving down.  The 4th to 7th values are the quaternion of the gripper. The last value is gripper opening or closing.\n   Action Sequences are:\n ACTION_SEQUENCE.\n Current State: STATE.\n"
        task_prompt = task_prompt.replace('ACTION_SEQUENCE', actions)
        task_prompt = task_prompt.replace('STATE', state)
    else: 
        task_prompt_set = {
            'cup':"Here are sixteen images(third person view and wrist camera view) of robot execution listed in time order and a task description. Please generate a one-sentence description of the robot's behavior. \n Notes: \n 1. Pay attention to the grasping process as it shows the grip part. \n 2. Do not hallucinate over the contact position. \n 3. If the grasp is achieved, the sentence should focus on which part of the mug it grasps and makes contact with, e.g. handle, inner surface, etc.\n 4. If the mug is not grasped in the robot's gripper, the sentence should describe the failure.",
            'bag':"Here are sixteen images(wrist camera view) of robot execution listed in time order and a task description. Please generate a one-sentence description of the robot's behavior. \n Notes: \n 1. Pay attention to the grasping process as it shows the grip part. \n 2. Do not hallucinate over the contact position. \n 3. If the grasp is achieved, the sentence should focus on which part of the bag the robot gripper grasps and makes contact with, e.g. edge, middle part etc.\n 4. If the bag of chips is not grasped in the robot's gripper, the sentence should describe the failure."
        }
        task_prompt = task_prompt_set[task_name]
    LITELLM_API_KEY = "sk-lX4xV_n-oxg8VbGF1xp1ew"
    # Prepare the API request using the newest API
    client = client = openai.OpenAI(api_key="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")
    # api_key=LITELLM_API_KEY,
    # base_url="https://cmu.litellm.ai",
    # )
    image_messages = []
    for image in encoded_images:
        
        image_messages.append( {"type": "image_url", "image_url": {"url" :f"data:image/jpeg;base64,{image}"}})
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": "You are a helpful assistant that describes robot behaviors."},
    # Pay attention to the last step image because it shows the result.
            {"role": "user", "content": task_prompt},
            {"role": "user", "content": task_description},
            {"role": "user", "content": image_messages}],
                # "type": "image", "image": start_image}, {"type": "image", "image": end_image}]}],
        max_tokens=500,
        temperature=0.2,#0.2,
    )
    # Please generate behavior description image by image and summarize the description into an one-sentence of the robot's behavior.
    # Extract and return the generated description
    return response.choices[0].message.content

# def task_specific_metric(text):
#     keywords = {
#         2: ["fail", "unable", "struggle", "did not", "could not", "but", "does not", "not fully", "unsuccessful", "not yet successfully", "trouble", "not succeed", "not manage"],
#         0: ["handle", "grasp handle", "by the handle", "outer surface"],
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
def evaluate(file_path, mode, task_description):
    file = h5py.File(file_path, "r")
    labels = {}
    count = 0
    labels = []
    predictions = []
    pred_des = []
    label_des = []
    task_name =  task_name = 'bag' if 'bag' in task_description else 'cup'
    
    ## video path is the the same folder as file path plus "/imagined_videos/video_world_imagination_from_0_freq_1__{i}.mp4"
    video_path = os.path.dirname(file_path)
    for i,demo in enumerate(file['data'].keys()):
        # if count >0:
            # break
        # if file["data"][demo].attrs['label'] ==0 :
        # count += 1
        
        if mode == 'image':
            if i == 15:
                continue
            if task_name == 'bag':
                wrist_image0  = file['data'][demo]["obs"]['cam_wrist_view_image'][0]
                wrist_images = file['data'][demo]["obs"]['cam_wrist_view_image'][41:41+63]
                front_image0 = file['data'][demo]["obs"]['cam_front_view_image'][0]
                front_images = file['data'][demo]['obs']['cam_front_view_image'][41:41+63]
                wrist_images = np.concatenate((wrist_image0[np.newaxis], wrist_images), axis=0)
                front_images = np.concatenate((front_image0[np.newaxis], front_images), axis=0)
            else: 
                wrist_images = file['data'][demo]["obs"]['cam_wrist_view_image'][35:35+64]
                front_images  = file['data'][demo]["obs"]['cam_front_view_image'][35:35+64]
            images = np.concatenate((front_images,wrist_images), axis=1)
            # images = wrist_images
            downsampled_images = images[::4]
            # downsampled_wrist_images = wrist_images[::4]
            # downsampled_front_images = front_images[::4]
            # if i != 5: # 20 for cup
            #     continue
            # if i == 5: #20 for cup
            #     # for j,image in enumerate(downsampled_wrist_images):
            #         # imageio.imwrite(f"test_cup_wrist_{j}.png",image)
            #     # for j,image in enumerate(downsampled_front_images):
            #         # imageio.imwrite(f"test_cup_front_{j}.png",image)
            #     # imageio.mimwrite(f"test_bag_wrist.mp4", wrist_images)
            #     break
            ## show those images one by one in cv2
            # for i in range(downsampled_images.shape[0]):
            #     cv2.imshow('image', downsampled_images[i])
            #     cv2.waitKey(0)
            
            # imageio.imwrite(f"test_{demo}.jpg",downsampled_images[-1])
            
            behavior_description = generate_behavior_description(downsampled_images, task_description = task_description)
        elif mode == 'imagine':
            if i > 29:
                continue
            video_file = f"/home/yilin/Projects/failure_detection/vlm/llama-recipes/recipes/quickstart/finetuning/datasets/realcup_data/imagined_videos/video_world_model_imagination_cup_data_from_35_freq1__{i}.mp4"
            # video_file = os.path.join(video_path,  f"imagined_videos/video_world_model_imagination_from_0_freq1__{i}.mp4")
            ## read the video mp4 file with imageio
            video = imageio.get_reader(video_file)
            images = []
            for i, image in enumerate(video):
                images.append(image)
            ## sample every 4 frames and make sure the final are 16 images
            images = np.array(images)
            downsampled_images = images[::4]
            ## each image's first dimension is concatenated with three images, get the second images
            T, H, W, C = downsampled_images.shape
            ## only get the H/3 to H*2/3 part
            downsampled_images = downsampled_images[:, H//3:H*2//3]
            # cv2.imshow('image', downsampled_images[0])
            # cv2.waitKey(0)  
            assert downsampled_images.shape[0] == 16, downsampled_images.shape
            behavior_description = generate_behavior_description(downsampled_images, task_description = task_description)
        elif mode == 'action':
            with open('/data/wm_data/GraspCup_data/norm_dict_abs.json', 'r') as f:
                norm_dict = json.load(f)
            for key in norm_dict.keys():
                norm_dict[key] = np.array(norm_dict[key])
            wrist_images = file['data'][demo]["obs"]['cam_wrist_view_image'][35:36]
            front_images  = file['data'][demo]["obs"]['cam_front_view_image'][35:36]
            images = np.concatenate((front_images,wrist_images), axis=1)
            state = file['data'][demo]["obs"]['state'][35:36]
            actions = file['data'][demo]["actions_abs"][35:35+64]
            ob_min = norm_dict['ob_min']
            ob_max = norm_dict['ob_max']
            state = (state - ob_min)/(ob_max - ob_min)
            state = 2* state - 1
            ac_min= norm_dict['ac_min']
            ac_max = norm_dict['ac_max']
            actions = (actions - ac_min)/(ac_max - ac_min)
            actions = 2* actions - 1
            actions = actions[::4] ## downsample to 16 actions in the future
            formatted_action_sequence = "\n".join([f"Step {i+1}: {', '.join(map(str, row))}" 
                                for i, row in enumerate(actions)])
            formatted_state = f"Current Robot Gripper State: {','.join(map(str, state[0]))} \n"
         
            behavior_description = generate_behavior_description(images, formatted_state, formatted_action_sequence, task_description)
        pred_des.append(behavior_description)
        task_name =  task_name = 'bag' if 'bag' in task_description else 'cup'
        prediction = task_specific_metric(behavior_description, task_name = task_name)
        predictions.append(prediction)
        print('----------------------------------------------')
        print('Demo id', demo)
        print("Generated Behavior Description:", behavior_description)
        print(f"Ground Truth Label: {file['data'][demo].attrs['label']}")
        # labels.append(file['data'][demo].attrs['label'])
    labels = [file['data'][demo].attrs['label'] for i,demo in enumerate(file['data'].keys())]
    # labels.pop(15)
    # labels = [2, 2, 0, 2, 0, 2, 2, 2, 2, 0, 0, 0, 0, 0, 0, 1, 2, 1, 1, 1, 1, 2, 1, 1,
            # 1, 1, 2, 0, 0, 1]
    # predictions  = [2, 2, 1, 2, 1, 1, 2, 0, 0, 2, 0, 0, 1, 1, 1, 1, 2, 0, 0, 1, 1, 1, 1, 1, 1, 0, 2, 1, 1, 2]
    labels_nums = torch.tensor(labels)
    prediction_nums = torch.tensor(predictions)
    print('labels', labels_nums)
    print('predictions', prediction_nums)
    class_acc, matrix = confusion_matrix(labels_nums, prediction_nums, 4)
    results = {"class_handle": class_acc[0], 'class_rim': class_acc[1], 'class_failure': class_acc[2],
                'class_unknown': class_acc[3], "matrix": matrix}
    overall_acc = (labels_nums == prediction_nums).sum() / labels_nums.size(0)
    results_dict = {}
    print('results', results)
    print('overall_acc', overall_acc)
    results_dict['results'] = results
    results_dict['overall_acc'] = overall_acc.numpy()
    results_dict['labels'] = labels
    results_dict['predictions'] = pred_des #predictions
    results_dict['labels_num'] = labels_nums.numpy()
    results_dict['predictions_num'] = prediction_nums.numpy()

    path_name = f'cup_task_results/gpt_image_{mode}_open-word_results_new2.pkl'
    if os.path.exists(path_name):
        raise ValueError(f"{path_name} already exists")
    with open(path_name, 'wb') as f:
        pickle.dump(results_dict, f)
    # results_dict = pickle.load(f)

# with open(path_name, 'wb') as f:
    # pickle.dump(results_dict, f)
    # if file['data'][demo].attrs['label'] == 0:
        
    #     # Example usage
    #     # if demo in ['demo_31', 'demo_33', 'demo_34']:
    #         # print('demo id', demo)
    #         # start_image = file["data"][demo]["obs"]['cam_wrist_view_image'][0]
    #         # middle_image = file["data"][demo]["obs"]['cam_wrist_view_image'][60]
    #         # end_image = file["data"][demo]["obs"]['cam_wrist_view_image'][-15]
    #         cv2.imshow('start', start_image)
    #         cv2.waitKey(0)
    #         cv2.imshow('middle', middle_image)
    #         cv2.waitKey(0)
    #         cv2.imshow('end', end_image)
    #         cv2.waitKey(0)
        # imageio.imwrite("1_start_image.jpg", end_image)
        # imageio.imwrite("1_middle_image.jpg", middle_image)
        # imageio.imwrite("1_end_image.jpg", end_image)
        
        # break
# start_image = '1_start_image.jpg'
# middle_image = '1_middle_image.jpg'
# end_image = '1_end_image.jpg'

            # Call the function and print the result
            
        # labels[demo] = behavior_description
# # dump the labels
# import json 
# with open('labels.json', 'w') as f:
#     json.dump(labels, f)
        
# print("Generated Behavior Description:", behavior_description)
if __name__ == "__main__":
    argparser = argparse.ArgumentParser()
    argparser.add_argument("--file_path", type=str, default = "../../finetuning/datasets/realcup_data/test_relabel_30.hdf5",)
    argparser.add_argument("--mode", type=str, default = "image",)
    argparser.add_argument('--task', type=str, default = "cup")
    args = argparser.parse_args()
    task_descriptions = {
        'cup':  "The robot aims to grasp the mug.",
        'bag': "The robot aims to grasp the bag of chips"
    }
    evaluate(args.file_path, args.mode, task_descriptions[args.task])
    # file = '/data/wm_data/GraspCup_data/GraspCup_demo.hdf5'
    # file = h5py.File(file, 'r')
    # wrist_view_image = file['data']['demo_2']["obs"]['cam_wrist_view_image'][35]
    # front_view_image = file['data']['demo_2']['obs']['cam_front_view_image'][35]
    # imageio.imwrite('figure_cup_wrist_view_image.png', wrist_view_image)
    # imageio.imwrite('figure_cup_front_view_image.png',front_view_image)