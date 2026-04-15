# networks.py
import torch
import torch.nn as nn
import torch.nn.functional as F

import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleCNN(nn.Module):
    def __init__(self, num_classes=6):
        super(SimpleCNN, self).__init__()
        # First convolutional layer:
        # - Input: 1-channel (grayscale) image of size 28x28.
        # - Output: 10 feature maps.
        # - Kernel size: 5, so output size becomes (28 - 5 + 1) = 24, i.e. 10 x 24 x 24.
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=10, kernel_size=5)
        
        # Batch normalization for the output of conv1 to stabilize training.
        self.bn1 = nn.BatchNorm2d(10)
        
        # Pooling to shrink size, just standard stuff
        # After pooling: 10 x 24 x 24 becomes 10 x 12 x 12.
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Second convolutional layer:
        # - Input: 10 feature maps!!!!
        # - Output: 20 feature maps.
        # - Kernel size: 5, so output size becomes (12 - 5 + 1) = 8, i.e. 20 x 8 x 8.
        self.conv2 = nn.Conv2d(in_channels=10, out_channels=20, kernel_size=5)
        
        self.bn2 = nn.BatchNorm2d(20)
        # After pooling the second time, spatial dimensions become 8/2 = 4: 20 x 4 x 4.
        
        # Fully connected layer:
        # - The flattened feature vector from the conv layers is of size 20*4*4 = 320.
        # - This layer reduces it to 50 features.
        self.fc1 = nn.Linear(20 * 4 * 4, 50)
        
        # Dropout layer to help prevent overfitting.
        self.dropout = nn.Dropout(p=0.5)
        
        # Final output layer mapping 50 features to the number of classes.
        self.fc2 = nn.Linear(50, num_classes)

    def forward(self, x):
        # conv → batchnorm → relu → pool
        x = self.pool(F.relu(self.bn1(self.conv1(x))))  # Output shape: 10 x 12 x 12
        
        # another conv → batchnorm → relu → pool
        x = self.pool(F.relu(self.bn2(self.conv2(x))))  # Output shape: 20 x 4 x 4
        
        # flatten before going into linear layers
        x = x.view(-1, 20 * 4 * 4)
        
        x = F.relu(self.fc1(x))  # hidden layer
        
        # Apply dropout for regularization.
        x = self.dropout(x)
        
         # output layer
        x = self.fc2(x)
        return x




class SimpleMLP(nn.Module):
    def __init__(self, num_classes=6):
        
        super(SimpleMLP, self).__init__()
        
        # The input images have size 28x28 pixels.
        # We flatten each image into a 784-dimensional vector.
        # Define the first fully connected layer: input dimension 784, output dimension 256.
        self.fc1 = nn.Linear(28 * 28, 256)
        
        # Define the second fully connected layer: input dimension 256, output dimension 128.
        self.fc2 = nn.Linear(256, 128)
        
        # Define the final fully connected layer: input dimension 128, output dimension num_classes.
        self.fc3 = nn.Linear(128, num_classes)

    def forward(self, x):
        # Flatten the input tensor from (batch_size, 1, 28, 28) to (batch_size, 784)
        x = x.view(-1, 28 * 28)
        
        # basic feedforward with ReLU in between
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        
        # output logits.
        x = self.fc3(x)
        return x
