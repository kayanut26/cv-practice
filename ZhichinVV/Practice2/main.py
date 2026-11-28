import argparse
import sys
import os
import numpy as np
import logging
import cv2 as cv
import json
from torchvision import datasets
from FeatureExtractor import FeatureExtractor
from BoW import BagOfWords, save_model, load_model

logging.basicConfig(level=logging.INFO, format='[ %(levelname)s ] %(message)s')
logger = logging.getLogger()

def cli_argument_parser():
    parser = argparse.ArgumentParser(description='Bag of visual words image classifier')
    subparsers = parser.add_subparsers(dest='mode', required=True)

    p_train = subparsers.add_parser('train', help='Train vocabulary and classifier')
    p_train.add_argument('-d', '--data', required=True, type=str, help='Path to dataset')
    p_train.add_argument('-s', '--split', required=True, type=str, help='Path to split.json')
    p_train.add_argument('f', '--features', required=True, type=str, help='Choice features SIFT or AlexNet')
    p_train.add_argument('-m', '--model', required=True, type=str, help='Where to save the model file')
    p_train.add_argument('-k', default=500, type=int, help='Number of visual words')

    p_test = subparsers.add_parser('test', help='Evaluate the model on the test split')
    p_train.add_argument('-d', '--data', required=True, type=str, help='Path to dataset')
    p_test.add_argument('-s', '--split', required=True, type=str)
    p_test.add_argument('-m', '--model', required=True, type=str, help='Path to saved model')
    p_test.add_argument('-o', '--output', type=str, default=None, help='Optional file to save classification results')

    p_predict = subparsers.add_parser('predict', help='Classify a single image')
    p_predict.add_argument('-m', '--model', required=True, type=str, help='Path to saved model')
    p_predict.add_argument('-i', '--image', required=True, type=str, help='Path to the image')
    p_predict.add_argument('-o', '--output', type=str, default=None, help='Optional path to save the BoW histogram plot (e.g. hist.png)')
    
    return parser.parse_args()

def read_image(img_path):
    if not os.path.isfile(img_path):
        raise FileNotFoundError(f'File not found: {img_path}')
    img = cv.imread(img_path, cv.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f'Failed to read the image: {img_path}')
    return img

def load_split(data_root, split_path, part):
    with open(split_path) as f:
        idx_list = json.load(f)['part']
    ds = datasets.Caltech101(root='data', download=False)
    images, labels = [], []
    for i in idx_list:
        img, label = ds[i]
        images.append(np.array(img.convert('L')))
        labels.append(label)
    return images, labels, ds.categories

def main():
    args = cli_argument_parser()
    try:
        if args.mode == "train":
            extractor = FeatureExtractor.get_features(args.__dict__)
            images, labels, class_names = load_split(args.data, args.split, 'train')
            des_list = [extractor.detect_and_compute(img.convert('RGB')) for img in images]

            bow = BagOfWords(args.k)
            bow.fit(des_list, labels, class_names)
            save_model(bow, args.model)

        elif args.mode == "test":
            images, labels, class_names = load_split(args.data, args.split, 'test')
            des_list = [extractor.detect_and_compute(img.convert('RGB')) for img in images]

            bow = load_model(args.model)

        elif args.mode == "predict":
            bow = load_model(args.model)
            extr = FeatureExtractor.get_features({"features": ["SIFT"]})
            des = extr.detect_and_compute(args.image)
            hist, class_name = bow.predict(des)

            # bow.visual_hist(hist)
            # print(class_name)       ------> через args.output

    except Exception as ex:
        logger.exception((f'{str(ex)}'))
        return 1

if __name__ == '__main__':
    sys.exit(main() or 0)
