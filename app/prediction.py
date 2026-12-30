import torch
import torch.nn as nn
import os

# Select CPU or GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Brain Age Prediction Model
class BrainAgeRegressor(nn.Module):
    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(1408, 512),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(128, 1)
        )

    def forward(self, x):
        return self.network(x)


# Model path
MODEL_PATH = os.path.join(
    os.path.dirname(__file__),
    "..",
    "models",
    "hybrid_brain_age_model.pth"
)

# Check whether the model exists
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")


# Load trained model
model = BrainAgeRegressor().to(device)

model.load_state_dict(
    torch.load(MODEL_PATH, map_location=device)
)

model.eval()


# Prediction function
def predict_brain_age(features):

    features = (
        torch.tensor(features, dtype=torch.float32)
        .reshape(1, -1)
        .to(device)
    )

    with torch.no_grad():
        prediction = model(features)

    return float(prediction.cpu().item())