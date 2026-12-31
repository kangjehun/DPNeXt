import argparse

class BaseOptions():
    def __init__(self):
        pass

    def initialize(self):
        parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
        parser.add_argument('--exp_name', type=str, required=True)
        parser.add_argument('--dataset_path', type=str, default='/path/to/dataset')
        parser.add_argument('--mode', type=str, default='train', choices=['train', 'test', 'speed'])
        parser.add_argument('--dataset', type=str, default='cityscapes', choices=['cityscapes', 'nyuv2'])
        return parser