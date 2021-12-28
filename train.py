#!/usr/bin/env python
# coding: utf-8
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import os
import sys
import argparse
import logging
from models import get_tiny, get_mobilenet, get_resnet18

# for visualization of loss curves
from torch.utils.tensorboard import SummaryWriter
import matplotlib.pyplot as plt


def get_dataloaders(path: str, img_size: int, batch_size: int, num_workers: int, val_split: float):
    """
    Get train and val dataloaders from the dataset

    Args:
        path: path to dataset
        img_size: size of image to be used fo training (bilinear interpolation is used)
        batch_size: batch size for dataloaders
        num_workers: workers to be used for loading data
        val_split: ratio of training data to use for validation

    Returns:
        train and val dataloaders
    """

    # configure data transforms for trainig and valing
    train_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])])

    # prepare datasets
    train_dataset = datasets.ImageFolder(path, transform=train_transform)

    # create training and validation splits
    val_size = round(len(train_dataset) * val_split)
    train_size = round(len(train_dataset) - val_size)

    # fix seed for creating the same split for each experiment
    train_data, val_data = torch.utils.data.random_split(
        train_dataset, [train_size, val_size], generator=torch.Generator().manual_seed(42))

    # prepare dataloaders
    train_loader = DataLoader(
        train_data, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_data, batch_size=batch_size,
                            shuffle=False, num_workers=num_workers)
    return train_loader, val_loader


def plot_hist(train_stat, val_stat, stat_name='accuracy', baseline=None, xmax=20, location='lower right'):
    """
    Helper function for creating matplotlib figures for training statistics
    """
    plt.plot(train_stat)
    plt.plot(val_stat)
    if baseline is not None:
        plt.hlines(baseline, 0, xmax, 'g')
    plt.title(f"Model {stat_name}")
    plt.ylabel(f"{stat_name}")
    plt.xlabel('epoch')
    if baseline is not None:
        plt.legend(['train', 'validation', 'baseline'], loc=location)
    else:
        plt.legend(['train', 'validation'], loc=location)
    plt.savefig(f"{stat_name}.png")
    plt.close()


def parse_args(args=sys.argv[1:]):
    """
    Utility function for parsing command line arguments
    """
    parser = argparse.ArgumentParser(
        description='A simple script for training an image classifier')
    parser.add_argument('--exp_name', type=str, default='baseline',
                        help='name of experiment - for saving model and tensorboard dir')
    parser.add_argument(
        "--DATA_DIR", default="./dataset cv ai 2021", help="path to Dataset")
    parser.add_argument("--val_split", type=float, default=0.2,
                        help="ratio of training data to use for validation")
    parser.add_argument(
        "--MODEL_CHOICE", default="tiny", choices=['resnet18', 'mobilenet', 'tiny'],
        help="select which model to load for testing")
    parser.add_argument("--max_epochs", type=int, default=5,
                        help="number of epochs to train the model for")
    parser.add_argument("--lr", type=float, default=1e-3,
                        help="base learning rate to use for training")
    parser.add_argument("--image_size", type=int, default=128,
                        help="image size for training")
    parser.add_argument("--batch_size", type=int, default=16,
                        help="batch size for data")
    parser.add_argument("--num_workers", type=int, default=4,
                        help="number of workers for loading data")
    parser.add_argument("--save_model", action="store_true",
                        help="to save the model at the end of each epoch in a folder called results")
    parser.add_argument("--tb", action="store_true",
                        help="to write results to tensorboard")
    parser.add_argument("--plot_stats", action="store_true",
                        help="to save matplotlib plots of train-val loss and accuracy")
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
    train_loader, val_loader = get_dataloaders(
        args.DATA_DIR, args.image_size, args.batch_size, args.num_workers, val_split=args.val_split)
    logging.info(f"Dataset Found and Loaded")

    # select model based on argument passed
    if args.MODEL_CHOICE == 'resnet18':
        model = get_resnet18()
    elif args.MODEL_CHOICE == 'mobilenet':
        model = get_mobilenet()
    else:
        model = get_tiny()

    logging.info(f"{args.MODEL_CHOICE} Model Loaded")

    # summary(model, (3, args.image_size, args.image_size), device='cpu')
    # send model to GPU
    model.to(device)

    # get loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, args.lr, epochs=args.max_epochs, steps_per_epoch=len(train_loader))

    # Setup Tensorboard
    # We're using two writers to visualize train and val results together
    if args.tb:
        writer_train = SummaryWriter(f'tb/{args.exp_name}/train')
        writer_val = SummaryWriter(f'tb/{args.exp_name}/val')

    # histograms
    train_acc_hist = []
    val_acc_hist = []
    train_loss_hist = []
    val_loss_hist = []

    # Training and validation Loop
    for epoch in range(args.max_epochs):
        model.train()

        # training statistics
        losses, acc, count = [], [], []
        for batch_idx, (xb, yb) in enumerate((train_loader)):
            # transfer data to GPU
            xb, yb = xb.to(device), yb.to(device)
            preds = model(xb)
            loss = criterion(preds, yb)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            scheduler.step()

            # calculating this way to account for the fact that the
            # last batch may have different batch size
            bs = xb.shape[0]
            # get number of right predictions
            correct_predictions = (preds.argmax(dim=1) == yb).float().sum()
            # add to list
            losses.append(
                bs*loss.item()), count.append(bs), acc.append(correct_predictions)

            # tensorboard
            if args.tb:
                writer_train.add_scalar(
                    'per_batch/train_loss', loss.item(), epoch*len(train_loader) + batch_idx)

        # accumulate/average statistics
        n = sum(count)
        train_loss_epoch = sum(losses)/n
        train_acc_epoch = sum(acc)/n

        train_loss_hist.append(train_loss_epoch)
        train_acc_hist.append(train_acc_epoch)

        if args.tb:
            # write to tensorboard
            writer_train.add_scalar(
                'per_epoch/losses', train_loss_epoch, epoch)
            writer_train.add_scalar(
                'per_epoch/accuracy', train_acc_epoch, epoch)

        model.eval()
        with torch.no_grad():
            losses, acc, count = [], [], []
            for batch_idx, (xb, yb) in enumerate((val_loader)):
                # transfer data to GPU
                xb, yb = xb.to(device), yb.to(device)
                preds = model(xb)
                loss = criterion(preds, yb)
                bs = xb.shape[0]
                # get number of right predictions
                correct_predictions = (preds.argmax(dim=1) == yb).float().sum()
                # add to list
                losses.append(
                    bs*loss.item()), count.append(bs), acc.append(correct_predictions)

                if args.tb:
                    writer_val.add_scalar(
                        'per_batch/val_loss', loss.item(), epoch*len(val_loader) + batch_idx)

        # accumulate/average statistics
        n = sum(count)
        val_loss_epoch = sum(losses)/n
        val_acc_epoch = sum(acc)/n

        val_loss_hist.append(val_loss_epoch)
        val_acc_hist.append(val_acc_epoch)

        if args.tb:
            # write to tensorboard
            writer_val.add_scalar('per_epoch/losses', val_loss_epoch, epoch)
            writer_val.add_scalar('per_epoch/accuracy', val_acc_epoch, epoch)

        print(f"Epoch{epoch}, train_accuracy:{train_acc_epoch:.4f}, val_accuracy:{val_acc_epoch:.4f}, train_loss:{train_loss_epoch:.4f}, val_loss:{val_loss_epoch:.4f}")

    logging.info("Finished training")

    if args.save_model:
        os.makedirs("results", exist_ok=True)
        save_path = f"results/{args.exp_name}_{args.MODEL_CHOICE}_epoch{epoch}_acc{val_acc_epoch:.4f}.pt"
        torch.save(model.state_dict(), save_path)
        logging.info(f"Model saved at {save_path}")

    if args.plot_stats:
        plot_hist(train_acc_hist, val_acc_hist, 'accuracy',
                  xmax=args.max_epochs, location='lower right')
        plot_hist(train_loss_hist, val_loss_hist, 'loss',
                  xmax=args.max_epochs, location='upper right')
        print("Finished plotting")
