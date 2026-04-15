import torch
from torch.utils.data import Dataset
from torchvision.datasets import FashionMNIST
import torchvision.transforms as transforms
import random
from torchvision.transforms import functional as TF

class FMNIST(Dataset):
    
    def __init__(self, train=True, transform=None, download=True,
             rotate_test=False, rotate_train=False, use_augmentations=False):
    
        """
        Initialize the FMNIST dataset.
        
        Args:
            train (bool): If True, load the training set; if False, load the test set.
            transform: A torchvision transform to apply to each image. If None, a default transform is used.(My assumption)
            download (bool): If True, download the dataset if not already available.
            rotate_test (bool): If True, apply random rotation to images in the test set.
            rotate_train (bool): If True, apply random rotation to images in the training/validation set.
        """
        # Set the mode (train or test) and rotation augmentation flags
        self.__train = train
        self.rotate_test = rotate_test
        self.rotate_train = rotate_train
        self.use_augmentations = use_augmentations

         # If no transform is provided, use a default transform.
        # If training and use_augmentations is True, add an extra augmentation (e.g., RandomHorizontalFlip).
        if transform is None:
            if train and use_augmentations:
                self.transform = transforms.Compose([
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.ToTensor(),
                    transforms.Normalize((0.5,), (0.5,))
                ])
            else:
                self.transform = transforms.Compose([
                    transforms.ToTensor(),
                    transforms.Normalize((0.5,), (0.5,))
                ])
        else:
            self.transform = transform

        # Define the selected class indices from the full FashionMNIST dataset.
        # FashionMNIST has 10 classes: [0: T-shirt/top, 1: Trouser, 2: Pullover, 3: Dress, 4: Coat,
        # 5: Sandal, 6: Shirt, 7: Sneaker, 8: Bag, 9: Ankle boot].
        # We select only the classes: 0, 1, 2, 7, 8, 9.
        self.selected_classes = [0, 1, 2, 7, 8, 9]
        
        # Create a dictionary mapping the new labels (0 to 5) to human-readable class names.
        self._label_dict = {
            0: "T-shirt/top",
            1: "Trouser",
            2: "Pullover",
            3: "Sneaker",
            4: "Bag",
            5: "Ankle Boot"
        }
        
        # Load the full FashionMNIST dataset (either training or test based on the 'train' flag)
        full_dataset = FashionMNIST(root='./data', train=train, download=download)
        
        # Filter the dataset to only include the selected classes and reassign labels to the range [0, 5].
        self.data = []
        self.targets = []
        for img, label in full_dataset:
            # Check if the sample's label is one of the selected classes.
            if label in self.selected_classes:
                # Reassign the label: find its new index in the selected_classes list.
                new_label = self.selected_classes.index(label)
                self.data.append(img)
                self.targets.append(new_label)

    def __len__(self):
        # Return the number of samples in the filtered dataset.
        return len(self.data)

    def __getitem__(self, idx):
        # Retrieve the image and its corresponding target (numeric label) using the index.
        img = self.data[idx]
        target = self.targets[idx]

        # Apply random rotation augmentation if the corresponding flag is active:
        # - For test data if rotate_test is True.
        # - For training/validation data if rotate_train is True.
        if (not self.__train and self.rotate_test) or (self.__train and self.rotate_train):
            angle = random.choice([0, 90, 180, 270])
            img = TF.rotate(img, angle)
        
        # Apply the transformation (e.g., ToTensor and Normalize) to the image.
        if self.transform:
            img = self.transform(img)
            
        # Return the transformed image and its new label.
        return img, target

    @property
    def train(self):
        # Read-only property to check if this dataset is for training.
        return self.__train

    @property
    def label_dict(self):
        # Read-only property to retrieve the mapping from numeric labels to class names.
        return self._label_dict
