import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

class DogSociabilityDataset(Dataset):
    def __init__(self, num_samples=1000):
        np.random.seed(42)
        self.num_samples = num_samples
        self.data = []
        self.labels = []

        for _ in range(num_samples):
            # Randomly assign a cue type: 0 (threatening) or 1 (positive)
            cue_type = np.random.choice([0, 1])
            # Simulate approach proportion, latency, and demeanor based on cue type
            if cue_type == 1:  # Positive cue
                approach_proportion = np.random.uniform(0.6, 1.0)
                approach_latency = np.random.uniform(0.5, 2.0)
                demeanor = np.random.uniform(0.7, 1.0)
            else:  # Threatening cue
                approach_proportion = np.random.uniform(0.0, 0.4)
                approach_latency = np.random.uniform(2.0, 5.0)
                demeanor = np.random.uniform(0.0, 0.5)

            self.data.append([cue_type, approach_proportion, approach_latency, demeanor])
            # Label: 1 for sociable, 0 for non-sociable
            self.labels.append(1 if cue_type == 1 else 0)

        self.data = torch.tensor(self.data, dtype=torch.float32)
        self.labels = torch.tensor(self.labels, dtype=torch.float32)

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]

class SociabilityModel(nn.Module):
    def __init__(self):
        super(SociabilityModel, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(4, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.fc(x)

def train_model(model, dataloader, criterion, optimizer, epochs=10):
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for inputs, labels in dataloader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs.squeeze(), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss/len(dataloader):.4f}")

def evaluate_model(model, dataloader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in dataloader:
            outputs = model(inputs)
            predictions = (outputs.squeeze() > 0.5).float()
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
    accuracy = correct / total
    print(f"Accuracy: {accuracy:.4f}")

if __name__ == '__main__':
    # Hyperparameters
    batch_size = 32
    learning_rate = 0.001
    epochs = 10

    # Prepare dataset and dataloaders
    dataset = DogSociabilityDataset(num_samples=1000)
    train_size = int(0.8 * len(dataset))
    test_size = len(dataset) - train_size
    train_dataset, test_dataset = torch.utils.data.random_split(dataset, [train_size, test_size])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # Initialize model, loss function, and optimizer
    model = SociabilityModel()
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # Train the model
    train_model(model, train_loader, criterion, optimizer, epochs)

    # Evaluate the model
    evaluate_model(model, test_loader)