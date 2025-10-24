import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import os
import argparse
import random
from IP import CutScoringPolicyMLP
SEED = 1
os.environ["PYTHONHASHSEED"] = str(SEED) 
random.seed(SEED); 
np.random.seed(SEED); 
torch.manual_seed(SEED) 
try: 
    torch.use_deterministic_algorithms(True) 
    torch.backends.cudnn.deterministic = True 
    torch.backends.cudnn.benchmark = False 
except Exception: 
    print("Warning: Could not set deterministic algorithms")


def train_model(data_path=None, model_save_path=None):
    default_data_path = 'data/train_MLP/training_data.npz'
    data_path = data_path or default_data_path
    if not os.path.exists(data_path):
        print(f"Error: Training data not found at {data_path}")
        print("Please run the data generation script first.")
        return

    print(f"Loading training data from {data_path}...")
    try:
        data = np.load(data_path)
        X_train = data['X']
        y_train = data['y']
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    X_tensor = torch.tensor(X_train, dtype=torch.float32)
    y_tensor = torch.tensor(y_train, dtype=torch.float32).view(-1, 1)

    print(f"Data loaded. Shapes: X={X_tensor.shape}, y={y_tensor.shape}")

    input_size = X_tensor.shape[1]
    model = CutScoringPolicyMLP(input_size=input_size)
    
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    num_epochs = 2000
    print("\n--- Starting Training ---")
    for epoch in range(num_epochs):
        model.train()
        
        # Forward pass
        outputs = model(X_tensor)
        loss = criterion(outputs, y_tensor)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        if (epoch + 1) % 100 == 0 or epoch == 0:
            print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.8f}')

    default_model_dir = 'data/models'
    if model_save_path is None:
        model_dir = default_model_dir
        if not os.path.exists(model_dir):
            os.makedirs(model_dir)
        model_save_path = os.path.join(model_dir, 'trained_mlp_policy.pth')
    else:
        model_dir = os.path.dirname(model_save_path)
        if model_dir and not os.path.exists(model_dir):
            os.makedirs(model_dir)
    torch.save(model.state_dict(), model_save_path)
    print(f"\nTrained model state dictionary saved to: {model_save_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train CutScoringPolicyMLP for a distribution.')
    parser.add_argument('--label', type=str, default='', help='Distribution label like m10_n20; if provided, will load data from data/train_MLP/{label}/training_data.npz and save model to data/models/{label}/trained_mlp_policy.pth')
    parser.add_argument('--data_path', type=str, default='', help='Explicit path to training data .npz; overrides --label')
    parser.add_argument('--model_path', type=str, default='', help='Explicit path to save model .pth; overrides --label')
    args = parser.parse_args()

    data_path = args.data_path if args.data_path else (f'data/train_MLP/{args.label}/training_data.npz' if args.label else None)
    model_path = args.model_path if args.model_path else (f'data/models/{args.label}/trained_mlp_policy.pth' if args.label else None)

    train_model(data_path=data_path, model_save_path=model_path)
