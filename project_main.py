import argparse
import os
import torch
import torch.backends.cudnn as cudnn
import random
import numpy as np
import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from torch.utils.data import DataLoader, random_split
from fmnist import FMNIST


def get_devices():
    """
    Check available device and return preferred one cuda > mps > cpu.
    """
    cuda_devices = [f'cuda:{i}' for i in range(torch.cuda.device_count())]
    if len(cuda_devices) > 0:
        return cuda_devices[0]
    else:
        return "cpu"
        
def set_seed(seed):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        cudnn.deterministic = True
        cudnn.benchmark = False
        

if __name__=="__main__":
    """Main method (will be called when executing the file)."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--train', action='store_true', help='whether the model should be trained')
    parser.add_argument('--evaluate', action='store_true', help='whether the model should be evaluated (either requires the path to the parameters of a trained model, or additionally the flag "--train")')
    parser.add_argument('--model-dir', type=str, default='model_checkpoints', help='directory in which the trained model is located/should be stored (assumes that the model parameters are stored in the file "best_model.pth", default="model_checkpoints")')
    parser.add_argument('--checkpoint', type=str, help='Concrete checkpoint. Can only used with evaluation and no training.')
    parser.add_argument('--epochs', type=int, default=20, help='maximum number of epochs (default=20)')
    parser.add_argument('--lr', type=float, default=0.001, help='learning rate (default=0.001)')
    parser.add_argument('--batch-size', type=int, default=32, help='batch size (default=32)')
    parser.add_argument('--seed', type=int, default=42, help='random seed (default=42)')
    parser.add_argument('--model', type=str, default='cnn', choices=['cnn', 'mlp'], help='model type: cnn or mlp')
    # New flags for rotation augmentations
    parser.add_argument('--rotate-test', action='store_true', help='activate random rotation augmentation for test data')
    parser.add_argument('--rotate-train', action='store_true', help='activate random rotation augmentation for training/validation data')
    parser.add_argument('--use-augmentations', action='store_true', 
                    help='Activate additional training augmentations (e.g., horizontal flip)')


    args = parser.parse_args()

    # Debug: Print hyperparameters to verify command-line arguments.
    print("Hyperparameters:", vars(args))

    # Set random seed for reproducibility.
    set_seed(args.seed)

    # Determine device.
    device = get_devices()
    gpus = 1 if "cuda" in device else 0
    print(f"Using device: {device}, GPUs: {gpus}")


    

   

    
    from networks import SimpleCNN, SimpleMLP
    from networks_lightning import FMNISTLightningModule

    # Create the model directory if it does not exist.
    if not os.path.exists(args.model_dir):
        os.makedirs(args.model_dir)

    # Setup logger and log hyperparameters.
    logger = TensorBoardLogger("tb_logs", name="fmnist")
    logger.log_hyperparams(vars(args))
    print(f"TensorBoard logs will be saved in: {logger.log_dir}")

    # Prepare the dataset:
    # For training/validation, pass rotate_train flag.
    full_train_dataset = FMNIST(train=True, rotate_train=args.rotate_train,use_augmentations=args.use_augmentations)
    total_train = len(full_train_dataset)
    val_size = int(0.2 * total_train)
    train_size = total_train - val_size
    train_dataset, val_dataset = random_split(full_train_dataset, [train_size, val_size])
    # For testing, pass rotate_test flag.
    test_dataset = FMNIST(train=False, rotate_test=args.rotate_test)


    print(f"Total training samples: {total_train}")
    print(f"Training samples: {train_size}, Validation samples: {val_size}")
    print(f"Test samples: {len(test_dataset)}")


    # Create DataLoaders.
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    # Select model type based on the provided flag.
    if args.model == 'cnn':
        model_instance = SimpleCNN(num_classes=6)
    elif args.model == 'mlp':
        model_instance = SimpleMLP(num_classes=6)
    else:
        raise ValueError("Unknown model type specified.")

    # Initialize the Lightning module.
    lightning_module = FMNISTLightningModule(model=model_instance, lr=args.lr)
    print("Lightning module initialized.")

    # Prepare callbacks only if training is requested.
    callbacks = []
    if args.train:
        early_stop_callback = EarlyStopping(
            monitor='val_acc',
            mode='max',
            patience=3,
            verbose=True
        )
        checkpoint_callback = ModelCheckpoint(
            monitor='val_acc',
            mode='max',
            dirpath=args.model_dir,
            filename='best_model',
            save_top_k=1,
            save_weights_only=True,
            verbose=True
        )
        callbacks = [early_stop_callback, checkpoint_callback]

    trainer = pl.Trainer(
        max_epochs=args.epochs,
        gpus=gpus,
        logger=logger,
        callbacks=callbacks
    )

    # Training phase.
    if args.train:
        print("Trainer initialized.")
        trainer.fit(lightning_module, train_dataloaders=train_loader, val_dataloaders=val_loader)

    # Evaluation phase.
    if args.evaluate:
        if args.train:
            best_checkpoint = checkpoint_callback.best_model_path
            if best_checkpoint == "":
                raise ValueError("No checkpoint was saved during training.")
            print(f"Evaluating model from best checkpoint: {best_checkpoint}")
            lightning_module = FMNISTLightningModule.load_from_checkpoint(
                best_checkpoint,
                model=model_instance,
                lr=args.lr
            )
        else:
            if args.checkpoint is None:
                raise ValueError("Checkpoint path must be provided for evaluation when not training.")
            print(f"Evaluating model from provided checkpoint: {args.checkpoint}")
            lightning_module = FMNISTLightningModule.load_from_checkpoint(
                args.checkpoint,
                model=model_instance,
                lr=args.lr
            )
        test_results = trainer.test(lightning_module, dataloaders=test_loader)
        print("Test results:", test_results)



    