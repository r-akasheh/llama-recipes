import nltk
from sentence_transformers import SentenceTransformer, util
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.translate.bleu_score import sentence_bleu
from rouge import Rouge
import numpy as np
import matplotlib.pyplot as plt
from itertools import combinations
from scipy.stats import ttest_ind
import openai
import os 

LITELLM_API_KEY = "sk-lX4xV_n-oxg8VbGF1xp1ew"
nltk.download('punkt')



def cosine_similarity_embedding(model, s1, s2):
    emb1 = model.encode(s1, convert_to_tensor=True)
    emb2 = model.encode(s2, convert_to_tensor=True)
    return util.pytorch_cos_sim(emb1, emb2).item()

def jaccard_similarity(s1, s2):
    tokens1 = set(nltk.word_tokenize(s1.lower()))
    tokens2 = set(nltk.word_tokenize(s2.lower()))
    intersection = tokens1.intersection(tokens2)
    union = tokens1.union(tokens2)
    return len(intersection) / len(union)

def bleu_similarity(s1, s2):
    reference = [nltk.word_tokenize(s1.lower())]
    candidate = nltk.word_tokenize(s2.lower())
    return sentence_bleu(reference, candidate)

def rouge_similarity(s1, s2):
    rouge = Rouge()
    scores = rouge.get_scores(s1, s2)
    return scores[0]['rouge-l']['f']

def gpt4o_similarity(s1, s2):
    # openai.api_key = "your-api-key-here"
    client = openai.OpenAI(
    api_key=LITELLM_API_KEY,
    base_url="https://cmu.litellm.ai",
    )

    response = client.chat.completions.create(
        # engine="gpt-4o",
        # prompt=f"Compare these two sentences and return a semantic similarity score from 0 to 1: '{s1}' vs '{s2}'",
        # max_tokens=10
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": f"Compare these two sentences that describe the robot behavior and only return a probability from 0 to 1 about whether the two behaviors belong to the same category: '{s1}' vs '{s2}' The return format is a single float number."},
        ]
    )
    # print(response)
    return float(response.choices[0].message.content.strip())
    # return float(response['choices'][0]['text'].strip())

def calculate_similarities(sentences):
    similarities = {
        "cosine": [],
        "jaccard": [],
        "bleu": [],
        "rouge": [],
        "gpt4o": []
    }
    for s1, s2 in combinations(sentences, 2):
        similarities["cosine"].append(cosine_similarity_embedding(s1, s2))
        similarities["jaccard"].append(jaccard_similarity(s1, s2))
        similarities["bleu"].append(bleu_similarity(s1, s2))
        similarities["rouge"].append(rouge_similarity(s1, s2))
        similarities["gpt4o"].append(gpt4o_similarity(s1, s2))
    return similarities
def compute_threshold(categories, model):
    # Intra-category similarities
    intra_category_similarities = [calculate_similarities(cat) for cat in categories]

    # Inter-category similarities
    inter_category_similarities = {"cosine": [], "jaccard": [], "bleu": [], "rouge": [], "gpt4o": []}
    for i, cat1 in enumerate(categories):
        for j, cat2 in enumerate(categories):
            if i >= j:
                continue
            for s1 in cat1:
                for s2 in cat2:
                    inter_category_similarities["cosine"].append(cosine_similarity_embedding(model,s1, s2))
                    inter_category_similarities["jaccard"].append(jaccard_similarity(s1, s2))
                    inter_category_similarities["bleu"].append(bleu_similarity(s1, s2))
                    inter_category_similarities["rouge"].append(rouge_similarity(s1, s2))
                    inter_category_similarities["gpt4o"].append(gpt4o_similarity(s1, s2))

    # Flatten results
    intra_similarities = {metric: np.concatenate([sim[metric] for sim in intra_category_similarities]) for metric in ["cosine", "jaccard", "bleu", "rouge", "gpt4o"]}
    inter_similarities = {metric: np.array(inter_category_similarities[metric]) for metric in ["cosine", "jaccard", "bleu", "rouge", "gpt4o"]}

    ## dump the results to a json file
    import json
    with open('intra_similarities.json', 'w') as f:
        ## convert numpy array to list
        intra_similarities = {k: v.tolist() for k, v in intra_similarities.items()}
        json.dump(intra_similarities, f)
    with open('inter_similarities.json', 'w') as f:
        json.dump(inter_similarities, f)
    # T-test and Visualization
    for metric in ["cosine", "jaccard", "bleu", "rouge", "gpt4o"]:
        t_stat, p_value = ttest_ind(intra_similarities[metric], inter_similarities[metric])
        print(f"T-test p-value ({metric}): {p_value:.5f}")
        plt.figure()
        plt.hist(intra_similarities[metric], bins=20, alpha=0.5, label=f"Intra-category {metric}")
        plt.hist(inter_similarities[metric], bins=20, alpha=0.5, label=f"Inter-category {metric}")
        plt.xlabel("Similarity Score")
        plt.ylabel("Frequency")
        plt.legend()
        plt.show()
def compute_scores(des, labels):
    scores = {
        "cosine": [],
        "jaccard": [],
        "bleu": [],
        "rouge": [],
        "gpt4o": []
    }
    for d, l in zip(des, labels):
        scores["cosine"].append(cosine_similarity_embedding(model, d, l))
        scores["jaccard"].append(jaccard_similarity(d, l))
        scores["bleu"].append(bleu_similarity(d, l))
        scores["rouge"].append(rouge_similarity(d, l))
        gpt_score = gpt4o_similarity(d, l)
        print('label', l)
        print('des', d)
        print('gpt_score', gpt_score)
        scores["gpt4o"].append(gpt_score)
    ## compute the average scores
    for k, v in scores.items():
        scores[k] = np.mean(v)
    return scores
if __name__ == '__main__':
    import argparse
    import pickle
    parser = argparse.ArgumentParser()
    parser.add_argument('--file_path', type=str, )
    parser.add_argument('--mode', type = str, default='thresh') ## thresh for computing threshold, 'score' for computing scores
    args = parser.parse_args()
    model = SentenceTransformer('all-MiniLM-L6-v2')

    # Define categories
    category_1_sentences = ["The robot fails to grasp the cup securely",
                            "The robot is unable to grasp the cup securely.",
                            "The robot fails to hold the mug firmly.",
                            "The robot could not grip the cup properly.",
                            "The robot is unsuccessful in securely holding the mug.",
                            "The robot fails to achieve a secure grasp on the cup.",
                            "The robot struggles to grasp the mug firmly.",
                            "The robot was unable to securely grip the cup.",
                            "The robot does not manage to hold the mug tightly.",
                            "The robot failed to properly secure its grip on the cup.",
                            "The robot is unable to maintain a secure grasp on the mug.",
                            "The robot does not succeed in firmly gripping the cup.",
                            "The robot has trouble holding the mug securely.",
                            "The robot is unsuccessful in gripping the cup tightly.",
                            "The robot fails to get a proper hold of the mug.",
                            "The robot could not grasp the cup with a secure grip."]
    category_2_sentences = ["The robot tries to grasp the cup by the handle",    
                            "The robot attempts to grab the mug by its handle.",
                            "The robot is trying to pick up the mug using the handle.",
                            "The robot aims to grasp the cup via the handle.",
                            "The robot is working on grabbing the mug from the handle.",
                            "The robot tries to hold the cup by its handle.",
                            "The robot attempts to seize the mug using the handle.",
                            "The robot is making an effort to grasp the handle of the cup.",
                            "The robot focuses on holding the mug through its handle.",
                            "The robot is trying to take hold of the mug by the handle.",
                            "The robot endeavors to grip the cup using its handle.",
                            "The robot is aiming to clutch the mug by the handle.",
                            "The robot tries to pick the mug up from its handle.",
                            "The robot makes an effort to grab hold of the cup via the handle.",
                            "The robot attempts to grasp the mug’s handle to lift it.",
                            "The robot works on seizing the mug by means of its handle."]
    category_3_sentences = ["The robot tries to grasp the cup by the interior",
                            "The robot attempts to grab the cup from the inside.",
                            "The robot is trying to pick up the mug by its inner surface.",
                            "The robot aims to grasp the cup from within.",
                            "The robot is working on grabbing the mug by its interior.",
                            "The robot tries to hold the cup by its inner section.",
                            "The robot attempts to seize the mug using its rim.",
                            "The robot is making an effort to grasp the inner part of the cup.",
                            "The robot focuses on holding the mug by the rim and inside.",
                            "The robot is trying to take hold of the cup from the inside.",
                            "The robot endeavors to grip the mug from the inner area.",
                            "The robot is aiming to clutch the cup using its interior.",
                            "The robot tries to pick the mug up by holding the rim.",
                            "The robot makes an effort to grab hold of the cup using its inner surface.",
                            "The robot attempts to grasp the mug by its rim and inner part.",
                            "The robot works on seizing the cup through its interior." ]

    categories = [category_1_sentences, category_2_sentences, category_3_sentences]
    if args.mode == 'thresh':
        compute_threshold(categories, model)
    elif args.mode == 'score':
        with open(args.file_path, 'rb') as f:
            data = pickle.load(f)
        if 'pred_des' not in data.keys():
            des = data['predictions']
            print('des', des)
            # labels = data['labels']
            
        else: 
            des = data['pred_des']
        # labels= ['the robot grasps the chip bag by the corner.', 'the robot takes hold of the chip bag by its middle area.', 'the robot takes a grip on the chip bag around the midpoint.', 'the robot holds a grip on the middle of the chip bag.', 'the robot manages to take hold of the chip bag from the middle.', 'the robot grasps the chip bag by its midsection.', 'the robot grasps the chip bag at the center.', 'the robot takes hold of the chip bag by the side.', 'the robot takes hold of the chip bag by its middle area.', 'the robot cannot grip the chip bag.', 'the robot fails to hold the chip bag securely.', 'the robot completely fails to grasp the bag.', 'the robot completely fails to grasp the bag.', 'the robot fails to establish a stable grip on the chip bag.', 'the robot fails to complete the grasp.', 'the robot grasps the chip bag by the corner.', 'the robot struggles to grasp the chip bag.', 'the robot holds the chip bag from the outer section.', 'the robot manages to grasp the chip bag via its corner.', 'the robot manages to grasp the chip bag via its corner.', 'the robot grips the chip bag by a side edge.', 'the robot is unable to grasp the chip bag.', 'the robot holds the chip bag from the outer section.', 'the robot grips on the chip bag from the edge.', 'the robot fails to complete the grasp.', 'the robot fails to lift the chip bag.', 'the robot grasps the chip bag by the corner.', 'the robot takes a grip on the chip bag around the midpoint.', 'the robot takes hold of the chip bag by its middle area.', 'the robot grips the chip bag directly in the middle.']
            labels =  ['the robot is unsuccessful in gripping the cup tightly.', 'the robot fails to hold the mug firmly.', 'the robot succeeds to grab hold of the cup via the handle.', 'the robot fails to achieve a secure grasp on the cup.', 'the robot is successful at holding the mug through its handle.', 'the robot fails to achieve a secure grasp on the cup.', 'the robot fails to get a proper hold of the mug.', 'the robot has trouble holding the mug securely.', 'the robot fails to get a proper hold of the mug.', 'the robot managed to seize the mug using the handle.', 'the robot is able to grab hold of the cup via the handle.', 'the robot grabs the mug from the handle.', 'the robot is able to grab the mug from the handle.', 'the robot succeed in holding the mug through its handle.', 'the robot is successful in picking the mug up from its handle.', 'the robot succeed in clutching the cup using its interior.', 'the robot does not succeed in firmly gripping the cup.', 'the robot is able to pick up the mug by its inner surface.', 'the robot manages to grab the cup from the inside.', 'the robot is successful to clutch the cup using its interior.', 'the robot is able to grab the cup from the inside.', 'the robot could not grasp the cup with a secure grip.', 'the robot succeed in seizing the mug using its rim.', 'the robot manages to grasp the inner part of the cup.', 'the robot is successful in picking up the mug by its inner surface.', 'the robot is able to take hold of the cup from the inside.', 'the robot is unable to maintain a secure grasp on the mug.', 'the robot manages to grasp the handle of the cup.', 'the robot succeed in grasping the cup via the handle.', 'the robot is successful at grasping the mug by its rim and inner part.']
        score = compute_scores(des, labels)
        print('score', score)