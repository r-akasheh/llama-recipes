import h5py 
import numpy as np
import os
import argparse
def split_train_eval(file1, output_dir, train_test_split = 300):
    """
    Split the data in file1 into training and evaluation data, excluding the demos in exclude_demos
    save them in train.hdf5 and test.hdf5 respectively
    """
    train_file   = os.path.join(output_dir, 'train.hdf5')
    test_file    = os.path.join(output_dir, 'eval.hdf5')
    f1 = h5py.File(file1, 'r')
    f_out = h5py.File(train_file, 'a')
    f_out2  = h5py.File(test_file, 'a')
    data_group = f_out.create_group('data')
    data_group = f_out['data']
    data_group2 = f_out2.create_group('data')
    data_group2 = f_out2['data']
    for attr_name in f1['data'].attrs:
        data_group.attrs[attr_name] = f1['data'].attrs[attr_name]
    # breakpoint()
    # # Copy datasets from the first file to the output file, excluding specified demos
    inds = np.argsort([int(elem[5:]) for elem in f1['data'].keys()])
    keys = [list(f1['data'].keys())[i] for i in inds]
    for i, key in enumerate(keys):
        # if key in exclude_demos:
            # print(f"Excluding {key} from {file1}")
            # continue
        if i < train_test_split :
            f1.copy(f'data/{key}', data_group, name = f'demo_{i+1}')
            print(f"Copied {key} from {file1} to train.hdf5")
        else: 
            f1.copy(f'data/{key}', data_group2, name = f'demo_{i+1 - train_test_split}')
            print(f'Coppied {key} from {file1} to test.hdf5')
    f1.close()
    f_out.close()
    f_out2.close()
            

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Split data into train and eval datasets') 
    parser.add_argument('--data_file', type=str, help='Path to the data file')
    parser.add_argument('--output_dir', type=str, help='Path to the output directory')
    parser.add_argument('--train_test_split', type=int, help='Number of demos to include in the training dataset')
    args = parser.parse_args()
    split_train_eval(args.data_file, args.output_dir, 300)