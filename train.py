import yaml
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split, Subset
from torchvision import datasets, transforms

torch.backends.cudnn.benchmark = True
#CUDA benchmarks (byef7as) different conv algorithms, bi na2e l asraa
import os

from model import build_model

import random
import numpy as np

#seeding kermel kell run ybalcho bnafs l mahhal. runs byetsarrafo almost identically ke marra
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

set_seed(42)

# Load config (YAML for easy editing)
with open('config.yaml', 'r') as f:
    config = yaml.safe_load(f)

# CIFAR-10 mean/std (standard)
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465) #those numbers represent the intensity of the red, green, and blue channels after analyzuing l CIFAR10 dataset
CIFAR10_STD  = (0.2470, 0.2435, 0.2616) #adde b3ad aan l mean la kl channel

#Augmentation and normalization for training
train_transform = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),

    # btaamil random augmentation operations
    transforms.RandAugment(num_ops=2, magnitude=9),

    transforms.ToTensor(),
    transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
])

'''
normalization ONLY for testing and Val
ma badna augmentation laenno l tests lezim ychoufo
w yaamlo testing aal actual pics mech rand
'''

test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
])

def get_loaders():
    # Ensure train and test data directories exist
    os.makedirs(config['paths']['train_dir'], exist_ok=True)
    os.makedirs(config['paths']['test_dir'], exist_ok=True)

    # Load the full training set
    dataset_train_full = datasets.CIFAR10(
        root=config['paths']['train_dir'],
        train=True,
        download=True,
        transform=train_transform
    )

    dataset_val_full = datasets.CIFAR10(
        root=config['paths']['train_dir'],
        train=True,
        download=False,              
        transform=test_transform    
    )

    dataset_test = datasets.CIFAR10(
        root=config['paths']['test_dir'],
        train=False,
        download=True,
        transform=test_transform
    )

    # Split train into train/val (e.g., 90% train, 10% val)
    val_split = config['hyperparameters'].get('val_split', 0.1)
    n_total = len(dataset_train_full)
    n_val = int(n_total * val_split)
    n_train = n_total - n_val


    g = torch.Generator().manual_seed(42)  # reproducible split
    perm = torch.randperm(n_total, generator=g).tolist()
    train_idx = perm[:n_train]
    val_idx = perm[n_train:]

    dataset_train = Subset(dataset_train_full, train_idx)
    dataset_val = Subset(dataset_val_full, val_idx)

    # Set test transform for validation set
    nw = config['hyperparameters']['num_workers']

    common = dict(
        num_workers=nw,
        pin_memory=True, 
        #batches are stored in pinned CPU memory kermel yrou7o aal GPU asraa 
        persistent_workers=(nw > 0),
        #Keeps DataLoader workers alive between epochs instead of recreating them
        prefetch_factor=2 if nw > 0 else None,
        #Each worker preloads batches ahead of time.
    )
    common = {k: v for k, v in common.items() if v is not None}

    dataloader_train = DataLoader(
        dataset_train,
        batch_size=config['hyperparameters']['batch_size'],
        shuffle=True,
        drop_last=True,
        #drops ekhir batch esa kenit azghar mnl batch size 
        **common
    )
    dataloader_val = DataLoader(
        dataset_val,
        batch_size=config['hyperparameters']['batch_size'],
        shuffle=False,
        **common
    )
    dataloader_test = DataLoader(
        dataset_test,
        batch_size=config['hyperparameters']['batch_size'],
        shuffle=False,
        **common
    )
    return dataloader_train, dataloader_val, dataloader_test


def evaluate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * labels.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    avg_loss = total_loss / total
    accuracy = 100 * correct / total
    return avg_loss, accuracy


import numpy as np


def mixup_data(x, y, alpha=1.0):
    """
    Applies MixUp augmentation.

    x: batch of images
    y: batch of labels
    alpha: controls strength of mixing

    Returns:
        mixed images
        labels_a
        labels_b
        lambda coefficient
    """

    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1

    batch_size = x.size()[0] #128

    # random shuffle of the batch
    index = torch.randperm(batch_size).to(x.device) #random permutation for the batch

    mixed_x = lam * x + (1 - lam) * x[index, :]  #every image becomes a blend of two different images

    y_a = y
    y_b = y[index]

    return mixed_x, y_a, y_b, lam

def train(model, dataloader_train, dataloader_val, criterion, optimizer, scheduler, device):
    model.train()
    epochs = config['hyperparameters']['epochs']
    for epoch in range(epochs):
        running_loss = 0.0
        with tqdm(
            dataloader_train,
            desc=f"Epoch {epoch+1}/{epochs}",
            leave=True,
            unit="batch"
        ) as progress_bar:
            for i, (inputs, labels) in enumerate(progress_bar):
                inputs = inputs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                #non_blocking bestaamela bi khalle l transfr CPU GPU ykoun async
                optimizer.zero_grad()
                inputs, targets_a, targets_b, lam = mixup_data(inputs, labels)
                outputs = model(inputs)
                loss = lam * criterion(outputs, targets_a) + (1 - lam) * criterion(outputs, targets_b)
                #^applying same to2sime tabaa l souwar aal loss calc (Weighted loss)^
                #NaN Detector   
                if not torch.isfinite(loss):
                    print(f"[STOP] Non-finite loss at epoch={epoch+1}, batch={i+1}, loss={loss.item()}")
                    print("LR:", optimizer.param_groups[0]["lr"])
                    # Check if outputs contain NaN/Inf (debug)
                    print("outputs finite:", torch.isfinite(outputs).all().item())
                    return
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()
                running_loss += loss.item()
                avg_loss = running_loss / (i + 1)
                progress_bar.set_postfix({'loss': avg_loss})
        avg_train_loss = running_loss / len(dataloader_train)
        val_loss, val_acc = evaluate(model, dataloader_val, criterion, device)
        print(f"Epoch {epoch+1} finished. Train loss: {avg_train_loss:.3f} | Val loss: {val_loss:.3f} | Val acc: {val_acc:.2f}%")
        scheduler.step()
    print('Finished Training')


# Function to test the neural network and print accuracy
def test(model, dataloader_test, device):
    model.eval()  # Set the model to evaluation mode
    correct = 0  # Count of correct predictions
    total = 0  # Total number of samples
    with torch.no_grad():  # No need to compute gradients during testing (save memory)
        for images, labels in dataloader_test:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)  # Get model predictions
            _, predicted = torch.max(outputs, 1)  # Get predicted class
            total += labels.size(0)  # Update total count
            correct += (predicted == labels).sum().item()  # Update correct count
    # Print accuracy as a percentage
    print(f'Accuracy of the network on the 10000 test images: {100 * correct / total:.2f} %')


def main():
    # Select device: use GPU if available, otherwise use CPU
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    # Get data loaders for training and testing
    dataloader_train, dataloader_val, dataloader_test = get_loaders()

    # Create the neural network and move it to the selected device
    model = build_model(num_classes=10).to(device)

    # Define the loss function (cross-entropy for classification)
    #I added lable smoothing la ma sir ktir confident bi ajwebto w reduces overfitting
    #it distributes a small portion of probability to other classes
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    # Define the optimizer (SGD with learning rate and momentum from config)
    optimizer = optim.SGD(
        model.parameters(),
        lr=config['hyperparameters']['lr'],
        momentum=config['hyperparameters']['momentum'],
        weight_decay=config['hyperparameters']['weight_decay'], #penalizes large w
        nesterov=True #look ahead before changing the direction of the gradient
    )

    '''
    we added a scheduler to the optimizer to change the learning rate dynamically during training
    bi ballich high baaden bi sir yenzal laenno bas ykoun 3ale bel awwal byetaallam b seraa bas 
    men 3ouz nwatti bel ekhir kermel ysir aam yaaamil fine tuning bas mech enno ktir yba3id
    '''
    # Warmup + Cosine scheduler:
    # - first 5 epochs: LR increases linearly from 0 -> base_lr
    # - remaining epochs: cosine annealing down to ~0
    warmup_epochs = 5
    total_epochs = config['hyperparameters']['epochs']


    cosine = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=total_epochs - warmup_epochs
    )

    warmup = optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=1e-3,   # start at 0.1% of base LR
        total_iters=warmup_epochs
    )

    scheduler = optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[warmup, cosine],
        milestones=[warmup_epochs]
    )


    train(model, dataloader_train, dataloader_val, criterion, optimizer, scheduler, device)
    test_loss, test_acc = evaluate(model, dataloader_test, criterion, device)
    print(f'Test loss: {test_loss:.3f} | Test acc: {test_acc:.2f}%')

    # Save the trained model's parameters to a file
    os.makedirs(os.path.dirname(config['paths']['model_path']), exist_ok=True)  # Create weights dir if missing
    torch.save(model.state_dict(), config['paths']['model_path']) # Save the model's parameters to a pth file
    print(f"Model saved to {config['paths']['model_path']}")

if __name__ == '__main__':
    main()
