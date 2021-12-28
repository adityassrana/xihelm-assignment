NOTE: For an image classification problem, I would generally use already existing libraries (for example [fastai](https://github.com/fastai/fastai) or [pytorch-lightning’s flash](https://github.com/PyTorchLightning/lightning-flash) which allow us to use their templates and train these models in in less than 15 lines of code, but then you wouldn’t have been able to evaluate my coding skills, so I wrote things from scratch using only PyTorch.

# Image Classification Task

The training-testing scripts can be used to train-evaluate an image classification model on any dataset that is organized as

````
-DATASET
    -class1/*
    -class2/*
````

You can decide how much training data to set aside for validation when creatintg the datasets. The default value is 0.2
## Training

Training can be run using

````
$ python train.py --DATA_DIR "./dataset cv ai 2021" --val_split 0.3 --MODEL_CHOICE tiny --lr 1e-3 --max_epochs 10 --image_size 128 --save_model --tb --plot_stats
````

### Full Script
````
$ python train.py -h
usage: train.py [-h] [--exp_name EXP_NAME] [--DATA_DIR DATA_DIR] [--MODEL_CHOICE {resnet18,mobilenet,tiny}] [--max_epochs MAX_EPOCHS] [--lr LR] [--image_size IMAGE_SIZE]
                [--batch_size BATCH_SIZE] [--num_workers NUM_WORKERS] [--save_model] [--tb] [--plot_stats]

A simple script for training an image classifier

optional arguments:
  -h, --help            show this help message and exit
  --exp_name EXP_NAME   name of experiment - for saving model and tensorboard dir
  --DATA_DIR DATA_DIR   path to Dataset
  --MODEL_CHOICE {resnet18,mobilenet,tiny}
                        select which model to load for testing
  --max_epochs MAX_EPOCHS
                        number of epochs to train the model for
  --lr LR               base learning rate to use for training
  --image_size IMAGE_SIZE
                        image size for training
  --batch_size BATCH_SIZE
                        batch size for data
  --num_workers NUM_WORKERS
                        number of workers for loading data
  --save_model          to save the model at the end of each epoch in a folder called results
  --tb                  to write results to tensorboard
  --plot_stats          to save matplotlib plots of train-val loss and accuracy

````

## Testing

For testing a model, choose the architecture of the model you want to test along with the path to that saved model. For optimal performance, image size used for training should be the one used for testing. Models available for testing are saved in the `results`  folder.

````
python test.py --MODEL_CHOICE tiny --MODEL_PATH results/baseline_tiny_epoch9_acc0.7429.pt --image_size 128
````

### Full Script
````
$ python test.py -h
usage: test.py [-h] [--DATA_DIR DATA_DIR] [--MODEL_CHOICE {resnet18,mobilenet,tiny}] [--MODEL_PATH MODEL_PATH] [--image_size IMAGE_SIZE] [--batch_size BATCH_SIZE]
               [--num_workers NUM_WORKERS]

A simple script for evaluating an image classifier

optional arguments:
  -h, --help            show this help message and exit
  --DATA_DIR DATA_DIR   path to Dataset
  --MODEL_CHOICE {resnet18,mobilenet,tiny}
                        select which model to load for testing
  --MODEL_PATH MODEL_PATH
                        specify path to the saved model
  --image_size IMAGE_SIZE
                        image size for data
  --batch_size BATCH_SIZE
                        batch size for data
  --num_workers NUM_WORKERS
                        number of workers for loading data
````