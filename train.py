
###############################################################################################################
### Objective:
### Create train.py that implements a clear, reproducible training workflow for PyTorch models.
### torchvision is not working on python 3.14,
### so created a venv (venv) with python 3.12 and installed torchvision
###############################################################################################################

import argparse
import os

'''
i) Command Line Interface:
Provide sensible arguments: --epochs, --batch-size, --lr, --data, --output-dir, --tracker {wandb,mlflow,none}
Include help text and argument validation
'''
def parse_args():
    """
    Defines and validates command line arguments
    """
    parser = argparse.ArgumentParser(
        description="PyTorch CIFAR-10 Training Pipeline with Configurable CLI",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument(
        '--epochs',
        type=int,
        default=2,
        help='Number of training epochs'
    )
    parser.add_argument(
        '--batch-size',
        type=int,
        default=4,
        help='Mini-batch size for DataLoaders'
    )
    parser.add_argument(
        '--lr',
        type=float,
        default=0.001,
        help='Learning rate'
    )
    parser.add_argument(
        '--data',
        type=str,
        default='./data',
        help='Directory path where dataset will be stored/downloaded'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='./outputs',
        help='Directory path where model checkpoints will be saved'
    )
    parser.add_argument(
        '--tracker',
        type=str,
        default='wandb',
        choices=['wandb', 'mlflow', 'none'],
        help='Experiment tracking backend tool to use'
    )
    parser.add_argument(
        '--wandb-key',
        type=str,
        default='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',
        help='Weights & Biases API key (from https://wandb.ai/authorize)'
    )

    # This argument is automatically set by torchrun for distributed training. It is not intended to be set manually.
    parser.add_argument(
        '--local-rank',
        type=int,
        default=int(os.environ.get('LOCAL_RANK', 0)),
        help='Local rank passed by torchrun (do not set manually)'
    )

    args = parser.parse_args()

    # Argument Validation
    if args.epochs <= 0:
        parser.error(f"Invalid --epochs {args.epochs}: must be a positive integer.")

    if args.batch_size <= 0:
        parser.error(f"Invalid --batch-size {args.batch_size}: must be a positive integer.")

    if args.lr <= 0.0:
        parser.error(f"Invalid --lr {args.lr}: must be a positive float.")

    os.makedirs(args.output_dir, exist_ok=True)

    return args



if __name__ == '__main__':

    # Parse args first — so --help exits before any imports
    args = parse_args()

    print("===============================")
    print(f"Configurations Loaded successfully!")
    print(f"Targeting Tracker: {args.tracker.upper()} | Learning Rate: {args.lr}")
    print("===============================")

    # imports after argparse so --help is instant
    import itertools
    import random
    import time
    import logging

    # error handling for missing dependencies with user-friendly message
    try:
        from tqdm import tqdm
        import matplotlib
        matplotlib.use('Agg')  # Use non-interactive backend for environments without display
        import matplotlib.pyplot as plt
        import numpy as np
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        import torch.optim as optim
        import torchvision
        from sklearn.metrics import confusion_matrix, classification_report
        from torchvision.transforms import v2
    except ImportError as e:
        print(f"Missing dependency: {e}")
        print("Fix: pip install -r requirements.txt")
        raise SystemExit(1)

    '''
    g) Reproducibility:
    Set random seeds for all random operations
    Note package versions in requirements.txt
    Specify any deterministic flags used
    '''
    
    def set_reproducibility(seed=42):
        """
        Sets random seeds across all libraries and configure PyTorch
        to use deterministic algorithms for exact reproducibility.
        """
        random.seed(seed)
        os.environ['PYTHONHASHSEED'] = str(seed)
        np.random.seed(seed)

        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # Safe to use for multi-GPU setup

        # Enforces the use of deterministic algorithms where available
        torch.use_deterministic_algorithms(True)

        print(f"Reproducibility using seed: {seed}")
        print("===============================")


    set_reproducibility(42)

    # add logging
    run_timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    runs_dir = os.path.join("runs", run_timestamp)
    os.makedirs(runs_dir, exist_ok=True)

    log_path = os.path.join(runs_dir, "train.log")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(message)s",
        datefmt="%H:%M:%S",
        handlers=[
            logging.FileHandler(log_path),
            logging.StreamHandler()
        ]
    )
    log = logging.getLogger(__name__)
    log.info(f"Log file: {log_path}")

    print(f"Logs will be saved to: {log_path}")



    # initialize the Distributed Process Group for multi-GPU training (if applicable)
    import torch.distributed as dist

    # check for available GPUs and initialize distributed training if more than 1 GPU is detected
    gpu_count = torch.cuda.device_count()
    log.info(f"Detected {gpu_count} GPU(s)" if gpu_count > 0 else "No GPU detected — using CPU")

    # check if in multi-process mode (world_size > 1)
    is_distributed = dist.is_available() and int(os.environ.get('WORLD_SIZE', 1)) > 1 and gpu_count > 1
    if gpu_count <= 1 and int(os.environ.get('WORLD_SIZE', 1)) > 1:
        log.info("Only 1 or no GPU available — falling back to single-process mode.")

    log.info(f"Distributed training mode: {is_distributed}")

    if is_distributed:
        # nccl is preferred for GPU, gloo is fallback for CPU
        dist.init_process_group(backend='nccl' if torch.cuda.is_available() else 'gloo')
        local_rank = args.local_rank
        rank = dist.get_rank()

        log.info(f"Initialized distributed process group: rank {rank}, local_rank {local_rank}")

    else:
        # Not in distributed mode, set local_rank and rank to 0 for single-process execution
        local_rank = 0
        rank = 0
        
        log.info("Running in single-process mode. No distributed training will be used.")

    log.info("===============================")

    '''
    b) Model Architecture:
    Create nn.Module with clear layer names and documented forward method
    Implement appropriate model for the chosen dataset
    Include model summary or parameter count
    '''

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(3, 6, 5)
            self.pool = nn.MaxPool2d(2, 2)
            self.conv2 = nn.Conv2d(6, 16, 5)
            self.fc1 = nn.Linear(16 * 5 * 5, 120)
            self.fc2 = nn.Linear(120, 84)
            self.fc3 = nn.Linear(84, 10)

        def forward(self, x):
            x = self.pool(F.relu(self.conv1(x)))
            x = self.pool(F.relu(self.conv2(x)))
            x = torch.flatten(x, 1) # flatten all dimensions except batch
            x = F.relu(self.fc1(x))
            x = F.relu(self.fc2(x))
            x = self.fc3(x)
            return x

    '''
    e) Evaluation and Metrics - helper function
    '''

    def plot_confusion_matrix(cm, target_names, title='Confusion Matrix', cmap=plt.cm.Blues):
        plt.figure(figsize=(10, 8))
        plt.imshow(cm, interpolation='nearest', cmap=cmap)
        plt.title(title, fontsize=16)
        plt.colorbar()
        tick_marks = np.arange(len(target_names))
        plt.xticks(tick_marks, target_names, rotation=45)
        plt.yticks(tick_marks, target_names)

        thresh = cm.max() / 2.
        for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
            plt.text(j, i, f"{cm[i, j]}",
                     horizontalalignment="center",
                     color="white" if cm[i, j] > thresh else "black")

        plt.tight_layout()
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.savefig(os.path.join(args.output_dir, 'confusion_matrix.png'), bbox_inches='tight')
        plt.close()
        log.info("Confusion matrix saved to outputs/confusion_matrix.png")
        log.info("===============================")

    '''
    a) Data Loading and Processing:
    Implement Dataset/DataLoader or use a torchvision dataset (e.g., MNIST/CIFAR-10)
    Print first batch shape for verification
    Handle data preprocessing and augmentation appropriately
    '''
    log.info("Data loading and processing...")

    transform = v2.Compose([
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])

    batch_size = args.batch_size

    trainset = torchvision.datasets.CIFAR10(root=args.data, train=True,
                                            download=True, transform=transform)
    train_sampler = torch.utils.data.DistributedSampler(trainset) if is_distributed else None
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size,
                                              shuffle=(train_sampler is None),
                                              sampler=train_sampler, num_workers=2)

    testset = torchvision.datasets.CIFAR10(root=args.data, train=False,
                                           download=True, transform=transform)
    testloader = torch.utils.data.DataLoader(testset, batch_size=batch_size,
                                             shuffle=False, num_workers=2)

    classes = ('plane', 'car', 'bird', 'cat',
               'deer', 'dog', 'frog', 'horse', 'ship', 'truck')



    log.info("--- Verification ---")
    dataiter = iter(trainloader)
    images, labels = next(dataiter)

    log.info(f"Image batch shape: {images.shape}")
    log.info(f"Label batch shape: {labels.shape}")
    log.info(f"Labels in this batch: {[classes[l] for l in labels]}")
    log.info("===============================")


    ###############################################################################################################
    # b) Model Architecture - instantiate model and print summary
    ###############################################################################################################

    log.info("Model Architecture and Parameter Summary:")
    net = Net()
    log.info(net)

    total_params = sum(p.numel() for p in net.parameters())
    trainable_params = sum(p.numel() for p in net.parameters() if p.requires_grad)

    log.info("--- Model Parameter Summary ---")
    log.info(f"Total Parameters:     {total_params:,}")
    log.info(f"Trainable Parameters: {trainable_params:,}")
    log.info("===============================")

    ###############################################################################################################
    '''
    c) Device and Optimization Setup:
    Use device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    Move model and data batches to appropriate device
    Define optimiser (e.g., Adam) and loss function (e.g., CrossEntropyLoss)
    '''
    ###############################################################################################################
    log.info("Setting up device, optimizer, and loss function...")

    if torch.cuda.is_available():
        device = torch.device(f'cuda:{local_rank}')
        torch.cuda.set_device(local_rank)
    else:
        device = torch.device('cpu')

    log.info(f"Using device: {device} (rank {rank})")


    net.to(device)
    if is_distributed:
        net = torch.nn.parallel.DistributedDataParallel(net, device_ids=[local_rank] if torch.cuda.is_available() else None)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(net.parameters(), lr=args.lr, momentum=0.9)

    log.info("Optimizer and Loss Function defined successfully.")
    log.info(f"Model successfully anchored to: {next(net.parameters()).device}")
    log.info("===============================")


    ###############################################################################################################
    '''
    d) Training Loop Implementation:
    Implement complete training loop:
    zero grads -> forward -> loss -> loss.backward() -> optimizer.step()
    Log epoch loss and at least one metric (e.g., accuracy)
    Include progress tracking and validation
    '''
    ###############################################################################################################

    # Emit short run header (device info, world size, configuration)
    log.info("===============================")
    log.info("          RUN HEADER           ")
    log.info("===============================")
    log.info(f"  Device:      {device}")
    log.info(f"  World Size:  {int(os.environ.get('WORLD_SIZE', 1))}")
    log.info(f"  Distributed: {is_distributed}")
    log.info(f"  Epochs:      {args.epochs}")
    log.info(f"  Batch Size:  {args.batch_size}")
    log.info(f"  LR:          {args.lr}")
    log.info(f"  Data Dir:    {args.data}")
    log.info(f"  Output Dir:  {args.output_dir}")
    log.info(f"  Tracker:     {args.tracker.upper()}")
    log.info("===============================")



    log.info("Starting Training Pipeline...")

    for epoch in range(args.epochs):

        net.train()

        running_loss = 0.0
        correct_train = 0
        total_train = 0

        start_time = time.time()

        # add progress bar with tqdm for training loop
        progress = tqdm(trainloader, desc=f"Epoch {epoch + 1}/{args.epochs}", unit="batch", leave=False)

        for i, data in enumerate(progress, 0):
            inputs, labels = data
            inputs, labels = inputs.to(device), labels.to(device)

            # handle CUDA out of memory errors gracefully with try-except
            try:
                optimizer.zero_grad()
                outputs = net(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                log.error("CUDA out of memory. Try reducing --batch-size (currently %d).", args.batch_size)
                raise SystemExit(1)

            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total_train += labels.size(0)
            correct_train += (predicted == labels).sum().item()

            progress.set_postfix(loss=f"{running_loss / (i + 1):.3f}", acc=f"{100 * correct_train / total_train:.1f}%")


        train_accuracy = 100 * correct_train / total_train

        net.eval()
        val_loss = 0.0
        correct_val = 0
        total_val = 0

        with torch.no_grad():
            for data in testloader:
                images, labels = data
                images, labels = images.to(device), labels.to(device)

                outputs = net(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total_val += labels.size(0)
                correct_val += (predicted == labels).sum().item()

        epoch_val_loss = val_loss / len(testloader)
        val_accuracy = 100 * correct_val / total_val
        epoch_time = time.time() - start_time

        log.info(f"====================================")
        log.info(f"End of Epoch {epoch + 1} Summary ({epoch_time:.1f}s):")
        log.info(f"Training Accuracy:   {train_accuracy:.2f}%")
        log.info(f"Validation Loss:     {epoch_val_loss:.3f}")
        log.info(f"Validation Accuracy: {val_accuracy:.2f}%")
        log.info(f"====================================")

    log.info('Finished Training pipeline ')


    ###############################################################################################################
    '''
    e) Evaluation and Metrics:
    Implement evaluation loop with torch.no_grad()
    Compute at least one metric (e.g., accuracy, precision, recall)
    Include confusion matrix for classification tasks
    '''
    ###############################################################################################################

    all_preds = []
    all_labels = []

    net.eval()

    with torch.no_grad():
        for data in testloader:
            images, labels = data

            images, labels = images.to(device), labels.to(device)

            outputs = net(images)
            _, predicted = torch.max(outputs, 1)

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    log.info("\n--- Classification Report ---")
    log.info(classification_report(all_labels, all_preds, target_names=classes))

    cm = confusion_matrix(all_labels, all_preds)
    plot_confusion_matrix(cm, target_names=classes)

    log.info("Confusion matrix plotted successfully.")
    log.info("===============================")


    ###############################################################################################################
    '''
    f) Checkpointing and Model Persistence:
    Save and load model state_dict
    Demonstrate short inference with reloaded model
    Implement best model saving based on validation metrics
    '''
    ###############################################################################################################
    log.info("Saving and loading model state_dict for checkpointing demonstration...")

    if rank == 0:
        s_PATH = os.path.join(args.output_dir, 'cifar_net.pt')
        torch.save(net.module.state_dict() if is_distributed else net.state_dict(), s_PATH)

    log.info(f"Successfully saved model state_dict to '{s_PATH}'")
    log.info("======================================")

    reloaded_net = Net()
    reloaded_net.load_state_dict(torch.load(s_PATH))
    log.info(f"Successfully loaded model state_dict from '{s_PATH}'")
    log.info("======================================")

    reloaded_net.to(device)
    reloaded_net.eval()

    dataiter = iter(testloader)
    images, labels = next(dataiter)

    images_dev = images.to(device)

    with torch.no_grad():
        outputs = reloaded_net(images_dev)
        _, predicted = torch.max(outputs, 1)

    log.info("-- Interference with Reloaded Model --")
    log.info(f"True labels: {labels}")
    log.info(f"Predicted labels: {predicted}")
    log.info("===============================")

    best_val_loss = float('inf')
    best_model_path = os.path.join(args.output_dir, 'best_cifar_net.pt')

    log.info("Starting training pipeline with best model checkpointing...")

    for epoch in range(3):

        net.train()
        running_loss = 0.0

        for i, data in enumerate(trainloader, 0):
            inputs, labels = data
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = net(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        epoch_train_loss = running_loss / len(trainloader)

        net.eval()
        val_loss = 0.0
        correct_val = 0
        total_val = 0

        with torch.no_grad():
            for data in testloader:
                images, labels = data
                images, labels = images.to(device), labels.to(device)

                outputs = net(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total_val += labels.size(0)
                correct_val += (predicted == labels).sum().item()

        epoch_val_loss = val_loss / len(testloader)
        val_accuracy = 100 * correct_val / total_val

        log.info(f"Epoch {epoch + 1}/3:")
        log.info(f"Train Loss: {epoch_train_loss:.4f} | Val Loss: {epoch_val_loss:.4f} | Val Accuracy: {val_accuracy:.2f}%")

        if epoch_val_loss < best_val_loss:
            log.info(f"Validation loss improved from {best_val_loss:.4f} to {epoch_val_loss:.4f}!")
            best_val_loss = epoch_val_loss

            if rank == 0:
                torch.save(net.module.state_dict() if is_distributed else net.state_dict(), best_model_path)            

            log.info(f"Saved best model weights to '{best_model_path}'")
        else:
            log.info("No improvement in validation loss. Skipping save.")
        

    log.info('Training Complete! The best model saved.')
    log.info("=====================================")

    ###############################################################################################################
    '''
    h) Experiment Tracking (Choose One):
    Weights & Biases (recommended): Log loss/metrics, config, and artifacts
    MLflow: Log params, metrics, and model file
    Manual CSV/JSON: Create structured log files if trackers unavailable
    '''
    # set up wandb : pip install wandb
    # login : python -m wandb login
    # W&B API key is configured. Use `python -m wandb login --relogin` to force relogin
    ###############################################################################################################
    log.info("Starting experiment tracking with Weights & Biases...")

    # set rank == 0 to avoid duplicate logging in distributed training. Only the main process (rank 0) will log to W&B.
    if args.tracker == 'wandb' and rank == 0:

        try:
            import wandb

            wandb.login(key=args.wandb_key)  # uses key if provided, else falls back to saved credentials

            # runs two trials with different learning rates to demonstrate W&B tracking of hyperparameters and metrics
            trial_lrs = [args.lr, args.lr * 10]

            for trial_lr in trial_lrs:
                log.info(f"Starting W&B trial with lr={trial_lr}")

                # reset model and optimizer for each trial
                trial_net = Net().to(device)
                trial_optimizer = optim.SGD(trial_net.parameters(), lr=trial_lr, momentum=0.9)

                wandb.init(
                    project="cifar10-pytorch",
                    reinit=True,
                    config={
                        "architecture": "CNN-Classic",
                        "dataset": "CIFAR-10",
                        "learning_rate": trial_lr,
                        "momentum": 0.9,
                        "batch_size": args.batch_size,
                        "epochs": args.epochs,
                        "seed": 42
                    }
                )

                best_val_loss = float('inf')
                best_model_path = os.path.join(args.output_dir, f'best_cifar10_lr{trial_lr}.pt')

                for epoch in range(args.epochs):

                    trial_net.train()
                    running_loss = 0.0
                    correct_train = 0
                    total_train = 0

                    for i, data in enumerate(trainloader, 0):
                        inputs, labels = data
                        inputs, labels = inputs.to(device), labels.to(device)

                        trial_optimizer.zero_grad()
                        outputs = trial_net(inputs)
                        loss = criterion(outputs, labels)
                        loss.backward()
                        trial_optimizer.step()

                        running_loss += loss.item()
                        _, predicted = torch.max(outputs.data, 1)
                        total_train += labels.size(0)
                        correct_train += (predicted == labels).sum().item()

                    epoch_train_loss = running_loss / len(trainloader)
                    epoch_train_acc = 100 * correct_train / total_train

                    trial_net.eval()
                    val_loss = 0.0
                    correct_val = 0
                    total_val = 0

                    with torch.no_grad():
                        for data in testloader:
                            images, labels = data
                            images, labels = images.to(device), labels.to(device)

                            outputs = trial_net(images)
                            loss = criterion(outputs, labels)

                            val_loss += loss.item()
                            _, predicted = torch.max(outputs.data, 1)
                            total_val += labels.size(0)
                            correct_val += (predicted == labels).sum().item()

                    epoch_val_loss = val_loss / len(testloader)
                    val_accuracy = 100 * correct_val / total_val

                    log.info(f"[lr={trial_lr}] Epoch {epoch + 1}/{args.epochs}: Train Loss: {epoch_train_loss:.4f} | Val Loss: {epoch_val_loss:.4f} | Val Acc: {val_accuracy:.2f}%")

                    wandb.log({
                        "epoch": epoch + 1,
                        "train/loss": epoch_train_loss,
                        "train/accuracy": epoch_train_acc,
                        "val/loss": epoch_val_loss,
                        "val/accuracy": val_accuracy
                    })

                    if epoch_val_loss < best_val_loss:
                        best_val_loss = epoch_val_loss
                        torch.save(trial_net.state_dict(), best_model_path)
                        artifact = wandb.Artifact(name=f"best-model-lr{trial_lr}", type="model")
                        artifact.add_file(best_model_path)
                        wandb.log_artifact(artifact)
                        log.info(f"New best model saved for lr={trial_lr}")

                wandb.finish()
                log.info(f"W&B run complete for lr={trial_lr}")

        except Exception as e:
            log.error(f"W&B tracking failed: {e}")
            log.error("Training completed but metrics were not logged to W&B.")

        log.info("======================================")
        log.info("End of train.py script execution.")
        log.info("======================================")

    # clean up distributed process group if we initialized it
    if is_distributed:
        dist.destroy_process_group()

        '''
        RESULT:
        Tracking run with wandb version 0.25.1
        Run data is saved locally in /kaggle/working/wandb/run-20260613_131421-lkswtl8g
        Syncing run true-tree-1 to Weights & Biases (docs)
        View project at https://wandb.ai/20154654-tafe-western-australia/cifar10-pytorch
        Starting Tracked Training Pipeline...
        Epoch 1/3: Train Loss: 0.9735 | Val Loss: 1.1190 | Val Accuracy: 60.91%
        Saved and uploaded new best model artifact!
        Epoch 2/3: Train Loss: 0.9265 | Val Loss: 1.0843 | Val Accuracy: 62.18%
        Saved and uploaded new best model artifact!
        Epoch 3/3: Train Loss: 0.8862 | Val Loss: 1.1130 | Val Accuracy: 62.34%
        Training Complete!

        Run summary:
        epoch             3
        train/accuracy    68.638
        train/loss        0.88617
        val/accuracy      62.34
        val/loss          1.11303

        Screenshots of W&B dashboard showing logged metrics and model artifact saved under wandb folder.
        '''


        '''
        --help result:
        (.venv) PS C:\\Users\\nyssa\\dev\\tafe\\DataProcessingAT2> python train.py --help
        usage: train.py [-h] [--epochs EPOCHS] [--batch-size BATCH_SIZE] [--lr LR] [--data DATA] [--output-dir OUTPUT_DIR] [--tracker {wandb,mlflow,none}]

        PyTorch CIFAR-10 Training Pipeline with Configurable CLI

        options:
        -h, --help            show this help message and exit
        --epochs EPOCHS       Number of training epochs (default: 2)
        --batch-size BATCH_SIZE
                                Mini-batch size for DataLoaders (default: 4)
        --lr LR               Learning rate (default: 0.001)
        --data DATA           Directory path where dataset will be stored/downloaded (default: ./data)
        --output-dir OUTPUT_DIR
                                Directory path where model checkpoints will be saved (default: ./outputs)
        --tracker {wandb,mlflow,none}
                                Experiment tracking backend tool to use: please choose wandb for this assignment (default: none)
        (.venv) PS C:\\Users\\nyssa\\dev\\tafe\\DataProcessingAT2> 


        '''