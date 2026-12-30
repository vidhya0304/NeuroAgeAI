import numpy as np
import nibabel as nib
from scipy.ndimage import zoom

import torch
import torch.nn as nn

from monai.networks.nets import SwinUNETR, DenseNet121


# ============================================================
# 1. LOAD MRI
# ============================================================

def load_mri(mri_path):

    if mri_path.endswith(".npy"):

        volume = np.load(mri_path).astype(np.float32)

        if volume.shape != (128, 128, 128):
            raise ValueError(
                f"Expected MRI shape (128, 128, 128), "
                f"but received {volume.shape}"
            )

        return volume

    elif mri_path.endswith(".nii") or mri_path.endswith(".nii.gz"):

        nii = nib.load(mri_path)

        volume = nii.get_fdata().astype(np.float32)

        if volume.ndim != 3:
            raise ValueError(
                f"Expected a 3D MRI, but received {volume.shape}"
            )

        min_value = np.min(volume)
        max_value = np.max(volume)

        if max_value > min_value:

            volume = (
                volume - min_value
            ) / (
                max_value - min_value
            )

        else:
            raise ValueError(
                "MRI contains no intensity variation."
            )

        target_shape = (128, 128, 128)

        zoom_factors = (
            target_shape[0] / volume.shape[0],
            target_shape[1] / volume.shape[1],
            target_shape[2] / volume.shape[2]
        )

        volume = zoom(
            volume,
            zoom_factors,
            order=1
        )

        return volume.astype(np.float32)

    else:

        raise ValueError(
            "Unsupported MRI format. "
            "Use .npy, .nii, or .nii.gz."
        )


def preprocess_mri(mri_path):

    return load_mri(mri_path).astype(np.float32)


# ============================================================
# 2. SWIN3D FEATURES
# ============================================================

def extract_swin_features(mri_volume):

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    swin3d = SwinUNETR(
        in_channels=1,
        out_channels=1,
        feature_size=24,
        spatial_dims=3
    ).to(device)

    swin3d.eval()

    mri_tensor = torch.tensor(
        mri_volume,
        dtype=torch.float32
    ).unsqueeze(0).unsqueeze(0).to(device)

    with torch.no_grad():

        hidden_states = swin3d.swinViT(
            mri_tensor,
            normalize=True
        )

        features = hidden_states[-1]

        features = torch.mean(
            features,
            dim=(2, 3, 4)
        )

    features = (
        features
        .cpu()
        .numpy()
        .reshape(-1)
    )

    if features.shape[0] != 384:
        raise ValueError(
            f"Expected 384 Swin features, "
            f"received {features.shape[0]}"
        )

    return features


# ============================================================
# 3. DENSENET3D FEATURES
# ============================================================

def extract_densenet_features(mri_volume):

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    densenet3d = DenseNet121(
        spatial_dims=3,
        in_channels=1,
        out_channels=1
    ).to(device)

    densenet3d.eval()

    feature_extractor = nn.Sequential(
        densenet3d.features,
        nn.AdaptiveAvgPool3d((1, 1, 1)),
        nn.Flatten()
    ).to(device)

    mri_tensor = torch.tensor(
        mri_volume,
        dtype=torch.float32
    ).unsqueeze(0).unsqueeze(0).to(device)

    with torch.no_grad():

        features = feature_extractor(
            mri_tensor
        )

    features = (
        features
        .cpu()
        .numpy()
        .reshape(-1)
    )

    if features.shape[0] != 1024:
        raise ValueError(
            f"Expected 1024 DenseNet features, "
            f"received {features.shape[0]}"
        )

    return features


# ============================================================
# 4. HYBRID BRAIN-AGE MODEL
# ============================================================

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


def load_brain_age_model():

    model = BrainAgeRegressor()

    model_path = (
        r"D:\NeuroAgeAI\models"
        r"\hybrid_brain_age_model.pth"
    )

    state_dict = torch.load(
        model_path,
        map_location="cpu"
    )

    model.load_state_dict(state_dict)

    model.eval()

    return model


# ============================================================
# 5. PREDICT BRAIN AGE
# ============================================================

def predict_brain_age(combined_features):

    if combined_features.shape[0] != 1408:

        raise ValueError(
            f"Expected 1408 features, "
            f"received {combined_features.shape[0]}"
        )

    model = load_brain_age_model()

    feature_tensor = torch.tensor(
        combined_features,
        dtype=torch.float32
    ).unsqueeze(0)

    with torch.no_grad():

        prediction = model(
            feature_tensor
        )

    predicted_age = float(
        prediction.item()
    )

    return predicted_age


# ============================================================
# 6. COMPLETE TEST
# ============================================================

if __name__ == "__main__":

    mri_path = (
        r"D:\NeuroAgeAI"
        r"\processed_dataset_3D"
        r"\IXI002.npy"
    )

    print()
    print("=" * 60)
    print("NEUROAGEAI BRAIN AGE PREDICTION TEST")
    print("=" * 60)

    # MRI
    print()
    print("1. Loading MRI...")

    mri_volume = preprocess_mri(
        mri_path
    )

    print(
        "MRI shape:",
        mri_volume.shape
    )

    # Swin
    print()
    print("2. Extracting Swin3D features...")

    swin_features = extract_swin_features(
        mri_volume
    )

    print(
        "Swin features:",
        swin_features.shape
    )

    # DenseNet
    print()
    print("3. Extracting DenseNet3D features...")

    densenet_features = extract_densenet_features(
        mri_volume
    )

    print(
        "DenseNet features:",
        densenet_features.shape
    )

    # Fusion
    print()
    print("4. Combining features...")

    combined_features = np.concatenate(
        [
            swin_features,
            densenet_features
        ]
    )

    print(
        "Combined features:",
        combined_features.shape
    )

    # Prediction
    print()
    print("5. Predicting brain age...")

    predicted_age = predict_brain_age(
        combined_features
    )

    print()
    print("=" * 60)
    print(
        f"Predicted Brain Age: "
        f"{predicted_age:.2f} years"
    )
    print("=" * 60)