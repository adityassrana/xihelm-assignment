#!/usr/bin/env python
# coding: utf-8
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchsummary import summary
import os
import sys
import argparse
import logging
from models import get_tiny, get_mobilenet, get_resnet18

# for visualization of loss curves
from torch.utils.tensorboard import SummaryWriter
import matplotlib.pyplot as plt


def get_dataloader(path: str, img_size: int, batch_size: int, num_workers: int):
    """
    generate test dataloader from the dataset

    Args:
        path: path to dataset
        img_size: size of image to be used
        batch_size: batch size for dataloaders
        num_workers: workers to be used for loading data

    Returns:
        test dataloader
    """

    # configure data transforms for trainig and valing
    test_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])])

    # prepare datasets
    test_data = datasets.ImageFolder(path, transform=test_transform)

    # prepare dataloaders
    test_loader = DataLoader(
        test_data, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    return test_loader


def parse_args(args=sys.argv[1:]):
    """
    Utility function for parsing command line arguments
    """
    parser = argparse.ArgumentParser(
        description='A simple script for evaluating an image classifier')
    parser.add_argument(
        "--DATA_DIR", default="./dataset cv ai 2021", help="path to Dataset")
    parser.add_argument(
        "--MODEL_CHOICE", default="tiny", choices=['resnet18', 'mobilenet', 'tiny'], help="select which model to load for testing")
    parser.add_argument(
        "--MODEL_PATH", default="checkpoint.pt", help="specify path to the saved model")
    parser.add_argument("--image_size", type=int, default=128,
                        help="image size for data")
    parser.add_argument("--batch_size", type=int, default=32,
                        help="batch size for data")
    parser.add_argument("--num_workers", type=int, default=4,
                        help="number of workers for loading data")
    args = parser.parse_args(args)
    return args


if __name__ == '__main__':

    logging.basicConfig(level=logging.INFO,
                        format='[%(levelname)s] - %(message)s')
    args = parse_args()
    logging.info(args)

    # CUDA settings
    if torch.cuda.is_available():
        logging.info('GPU is available, setting device to CUDA')
    else:
        logging.warning('No GPU found. Training on CPU')
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # get dataloaders
    test_loader = get_dataloader(
        args.DATA_DIR, args.image_size, args.batch_size, args.num_workers)
    logging.info(f"Dataset Found and Loaded")

    # select model based on argument passed
    if args.MODEL_CHOICE == 'resnet18':
        model = get_resnet18()
    elif args.MODEL_CHOICE == 'mobilenet':
        model = get_mobilenet()
    else:
        model = get_tiny()

    # load checkpoint
    checkpoint = torch.load(args.MODEL_PATH)
    # load model
    try:
        model.load_state_dict(checkpoint)
    except:
        logging.info(
            "The saved model does not correspond to the model that was loaded")

    summary(model, (3, args.image_size, args.image_size), device='cpu')
    # send model to GPU
    model.to(device)

    model.eval()
    with torch.no_grad():
        acc, count = [], []
        for batch_idx, (xb, yb) in enumerate((test_loader)):
            # transfer data to GPU
            xb, yb = xb.to(device), yb.to(device)
            preds = model(xb)
            bs = xb.shape[0]
            # get number of right predictions
            correct_predictions = (preds.argmax(dim=1) == yb).float().sum()
            # add to list
            count.append(bs), acc.append(correct_predictions)

        # calculating this way to account for the fact that the
        # last batch may have different batch size
        # accumulate/average statistics
        n = sum(count)
        test_acc_epoch = sum(acc)/n
    print(f"Accuracy on test set is :{test_acc_epoch:.4f}")
