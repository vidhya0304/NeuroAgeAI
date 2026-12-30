# ============================================================
# NeuroAgeAI - Final Dashboard Application
# ============================================================

import os
import csv
import numpy as np
import streamlit as st
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

# ------------------------------------------------------------
# Optional NIfTI support
# ------------------------------------------------------------

try:
    import nibabel as nib
    NIBABEL_AVAILABLE = True
except ImportError:
    NIBABEL_AVAILABLE = False


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="NeuroAgeAI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = r"D:\NeuroAgeAI"

FEATURE_DIR = os.path.join(
    BASE_DIR,
    "features"
)

SPLIT_DIR = os.path.join(
    BASE_DIR,
    "processed_dataset_3D",
    "splits"
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "models"
)

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "improved_hybrid_brain_age_model.pth"
)


# ============================================================
# MODEL DEFINITION
# ============================================================

class ImprovedBrainAgeRegressor(nn.Module):

    def __init__(self):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(1408, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.25),

            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.20),

            nn.Linear(256, 64),
            nn.ReLU(),

            nn.Linear(64, 1)
        )

    def forward(self, x):

        return self.network(x)


# ============================================================
# LOAD VERIFIED MODEL
# ============================================================

@st.cache_resource
def load_model():

    if not os.path.exists(MODEL_PATH):

        raise FileNotFoundError(
            f"Improved model was not found:\n\n"
            f"{MODEL_PATH}"
        )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=False
    )

    model = ImprovedBrainAgeRegressor()

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    scaler_mean = np.asarray(
        checkpoint["scaler_mean"],
        dtype=np.float32
    ).reshape(-1)

    scaler_scale = np.asarray(
        checkpoint["scaler_scale"],
        dtype=np.float32
    ).reshape(-1)

    if scaler_mean.shape != (1408,) or scaler_scale.shape != (1408,):
        raise ValueError(
            "The saved scaler must contain exactly 1408 values "
            "for both mean and scale."
        )

    if not np.all(np.isfinite(scaler_mean)):
        raise ValueError("Scaler mean contains non-finite values.")

    if not np.all(np.isfinite(scaler_scale)) or np.any(scaler_scale <= 0):
        raise ValueError("Scaler scale contains invalid or non-positive values.")

    return (
        model,
        scaler_mean,
        scaler_scale
    )


# ============================================================
# LOAD SUBJECT METADATA
# ============================================================

@st.cache_data
def load_split_metadata():

    split_files = {

        "train":
            "train_clean.csv",

        "validation":
            "validation_clean.csv",

        "test":
            "test_clean.csv"
    }

    metadata = {}

    for split_name, filename in split_files.items():

        csv_path = os.path.join(
            SPLIT_DIR,
            filename
        )

        if not os.path.exists(csv_path):
            continue

        with open(
            csv_path,
            "r",
            encoding="utf-8-sig",
            newline=""
        ) as file:

            reader = csv.DictReader(file)

            for row_index, row in enumerate(reader):

                subject_id = (
                    row.get(
                        "subject_id",
                        ""
                    ).strip()
                )

                if subject_id == "":
                    continue

                age = None

                age_text = (
                    row.get(
                        "age_years",
                        ""
                    ).strip()
                )

                if age_text != "":

                    try:

                        age = float(
                            age_text
                        )

                    except ValueError:

                        age = None

                metadata[
                    subject_id.lower()
                ] = {

                    "subject_id":
                        subject_id,

                    "split":
                        split_name,

                    "row_index":
                        row_index,

                    "age":
                        age
                }

    return metadata


# ============================================================
# LOAD FEATURES FOR A SPLIT
# ============================================================

@st.cache_data
def load_feature_arrays(
    split_name
):

    if split_name == "train":

        swin_path = os.path.join(
            FEATURE_DIR,
            "train_features.npy"
        )

        dense_path = os.path.join(
            FEATURE_DIR,
            "train_densenet_features.npy"
        )

    elif split_name == "validation":

        swin_path = os.path.join(
            FEATURE_DIR,
            "val_features.npy"
        )

        dense_path = os.path.join(
            FEATURE_DIR,
            "val_densenet_features.npy"
        )

    elif split_name == "test":

        swin_path = os.path.join(
            FEATURE_DIR,
            "test_features.npy"
        )

        dense_path = os.path.join(
            FEATURE_DIR,
            "test_densenet_features.npy"
        )

    else:

        raise ValueError(
            f"Unknown split: {split_name}"
        )

    if not os.path.exists(
        swin_path
    ):

        raise FileNotFoundError(
            f"Missing Swin feature file:\n{swin_path}"
        )

    if not os.path.exists(
        dense_path
    ):

        raise FileNotFoundError(
            f"Missing DenseNet feature file:\n{dense_path}"
        )

    swin_features = np.load(
        swin_path
    )

    dense_features = np.load(
        dense_path
    )

    return (
        swin_features,
        dense_features
    )


# ============================================================
# FIND SUBJECT FEATURES
# ============================================================

def get_subject_features(
    subject_id,
    metadata
):

    key = subject_id.lower()

    if key not in metadata:

        return None

    info = metadata[key]

    split_name = info["split"]

    row_index = info["row_index"]

    swin_features, dense_features = (
        load_feature_arrays(
            split_name
        )
    )

    if row_index >= len(
        swin_features
    ):

        return None

    if row_index >= len(
        dense_features
    ):

        return None

    # The CSV row index is only valid if the CSV order matches the
    # order used when the corresponding feature arrays were generated.
    # The source files do not contain a subject-ID index inside the arrays,
    # so this ordering assumption cannot be independently proven here.
    if swin_features.ndim != 2 or swin_features.shape[1] != 384:
        raise ValueError(
            f"Expected Swin features with shape (N, 384); "
            f"received {swin_features.shape}."
        )

    if dense_features.ndim != 2 or dense_features.shape[1] != 1024:
        raise ValueError(
            f"Expected DenseNet features with shape (N, 1024); "
            f"received {dense_features.shape}."
        )

    swin = swin_features[
        row_index
    ]

    dense = dense_features[
        row_index
    ]

    combined = np.concatenate(
        [
            swin,
            dense
        ]
    )

    if combined.shape != (1408,):
        raise ValueError(
            f"Expected 1408 features but received {combined.shape}."
        )

    if not np.all(np.isfinite(combined)):
        raise ValueError(
            "The selected feature vector contains NaN or infinite values."
        )

    return (
        combined,
        info
    )


# ============================================================
# LOAD MRI
# ============================================================

def load_mri_file(
    uploaded_file
):

    filename = uploaded_file.name.lower()

    # --------------------------------------------------------
    # NPY
    # --------------------------------------------------------

    if filename.endswith(
        ".npy"
    ):

        volume = np.load(
            uploaded_file
        )

    # --------------------------------------------------------
    # NIFTI
    # --------------------------------------------------------

    elif (
        filename.endswith(".nii")
        or
        filename.endswith(".nii.gz")
    ):

        if not NIBABEL_AVAILABLE:

            raise RuntimeError(
                "NiBabel is not installed. "
                "Please install nibabel to use NIfTI files."
            )

        import tempfile

        suffix = ".nii.gz"

        with tempfile.NamedTemporaryFile(
            suffix=suffix,
            delete=False
        ) as temp_file:

            temp_path = temp_file.name

            temp_file.write(
                uploaded_file.read()
            )

        try:

            image = nib.load(
                temp_path
            )

            volume = image.get_fdata()

        finally:

            try:
                os.remove(
                    temp_path
                )
            except Exception:
                pass

    else:

        raise ValueError(
            "Unsupported MRI format. "
            "Please use .npy, .nii or .nii.gz."
        )

    volume = np.asarray(
        volume,
        dtype=np.float32
    )

    volume = np.squeeze(
        volume
    )

    if volume.ndim != 3:

        raise ValueError(
            "MRI must be a 3D volume. "
            f"Received shape: {volume.shape}"
        )

    return volume


# ============================================================
# NORMALIZE MRI FOR VISUALIZATION
# ============================================================

def normalize_for_display(
    volume
):

    volume = np.nan_to_num(
        volume,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    low = np.percentile(
        volume,
        1
    )

    high = np.percentile(
        volume,
        99
    )

    if high <= low:

        return np.zeros_like(
            volume
        )

    volume = np.clip(
        volume,
        low,
        high
    )

    volume = (
        volume - low
    ) / (
        high - low
    )

    return volume


# ============================================================
# MRI VISUALIZATION
# ============================================================

def create_mri_figure(
    volume
):

    volume = normalize_for_display(
        volume
    )

    x, y, z = volume.shape

    axial = volume[
        :,
        :,
        z // 2
    ]

    coronal = volume[
        :,
        y // 2,
        :
    ]

    sagittal = volume[
        x // 2,
        :,
        :
    ]

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(12, 4)
    )

    axes[0].imshow(
        np.rot90(axial),
        cmap="gray"
    )

    axes[0].set_title(
        "Axial View"
    )

    axes[1].imshow(
        np.rot90(coronal),
        cmap="gray"
    )

    axes[1].set_title(
        "Coronal View"
    )

    axes[2].imshow(
        np.rot90(sagittal),
        cmap="gray"
    )

    axes[2].set_title(
        "Sagittal View"
    )

    for axis in axes:

        axis.axis("off")

    fig.tight_layout()

    return fig


# ============================================================
# PREDICT BRAIN AGE
# ============================================================

def predict_brain_age(
    combined_features
):

    model, scaler_mean, scaler_scale = (
        load_model()
    )

    features = np.asarray(
        combined_features,
        dtype=np.float32
    )

    if features.shape != (
        1408,
    ):

        raise ValueError(
            "The combined feature vector "
            f"must contain 1408 values. "
            f"Received {features.shape}."
        )

    if not np.all(np.isfinite(features)):
        raise ValueError("Input features contain NaN or infinite values.")

    if scaler_mean.shape != (1408,) or scaler_scale.shape != (1408,):
        raise ValueError("Saved scaler dimensions do not match the 1408 input features.")

    if not np.all(np.isfinite(scaler_scale)) or np.any(scaler_scale <= 0):
        raise ValueError("Saved scaler contains invalid scale values.")

    features = (features - scaler_mean) / scaler_scale

    if not np.all(np.isfinite(features)):
        raise ValueError("Scaled features contain NaN or infinite values.")

    tensor = torch.tensor(
        features,
        dtype=torch.float32
    ).unsqueeze(0)

    with torch.no_grad():

        prediction = model(
            tensor
        ).item()

    prediction = float(prediction)

    if not np.isfinite(prediction):
        raise ValueError("The model produced a non-finite prediction.")

    return prediction


# ============================================================
# DESCRIPTIVE BRAIN AGE GAP TEXT
# ============================================================

def describe_bag(bag):
    """Describe the arithmetic direction only; this is not a clinical score."""

    if bag > 0:
        return "Predicted brain age is higher than the entered chronological age."
    if bag < 0:
        return "Predicted brain age is lower than the entered chronological age."
    return "Predicted brain age equals the entered chronological age."


# ============================================================
# REPORT
# ============================================================

def generate_report(result):
    report = f"""
NEUROAGEAI
Brain Age Estimation — Research Demonstration
=============================================

Subject ID: {result["subject_id"]}
Feature split: {result["split"]}

Chronological Age: {result["chronological_age"]:.2f} years
Predicted Brain Age: {result["brain_age"]:.2f} years
Brain Age Gap (predicted age - chronological age): {result["bag"]:+.2f} years

Interpretation:
{result["direction"]}

MODEL EVALUATION REFERENCE
---------------------------------------------
Test subjects: 585
MAE: 4.3485 years
RMSE: 6.8161 years
R²: 0.8850

These reported metrics describe evaluation of the saved-feature regression
model on its reported test set. They do not establish end-to-end performance
for arbitrary uploaded MRI scans.

IMPORTANT LIMITATIONS
---------------------------------------------
This application retrieves precomputed feature arrays by subject ID. It does
not extract features from the uploaded MRI itself. The association between
CSV row order and feature-array row order must match the original extraction
order; this code cannot independently verify that association.

The extractor notebooks instantiate Swin3D and DenseNet3D models without
loading established trained extractor weights. Consequently, this application
does not provide a verified end-to-end MRI-to-age pipeline.

Brain Age Gap is a model-derived numerical difference, not a diagnosis,
validated clinical score, or proof of neurological disease. This research
demonstration is not intended for clinical decision-making.

No Grad-CAM result is provided because a compatible, validated gradient path
for the current prediction pipeline has not been established.
=============================================
"""
    return report


# ============================================================
# SESSION STATE
# ============================================================

if "prediction_result" not in st.session_state:

    st.session_state.prediction_result = None


if "uploaded_volume" not in st.session_state:

    st.session_state.uploaded_volume = None


if "uploaded_filename" not in st.session_state:

    st.session_state.uploaded_filename = None


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title(
    "🧠 NeuroAgeAI"
)

st.sidebar.caption(
    "MRI Brain Age Analysis"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Upload MRI",
        "Results",
        "Download Report",
        "About"
    ]
)

st.sidebar.markdown(
    "---"
)

st.sidebar.info(
    "Research prototype for "
    "MRI-based brain-age estimation."
)


# ============================================================
# HOME PAGE
# ============================================================

if page == "Home":

    st.title(
        "🧠 NeuroAgeAI"
    )

    st.subheader(
        "AI-Based Brain Age Estimation from MRI"
    )

    st.write(
        """
        NeuroAgeAI is a research-oriented system
        that estimates brain age from MRI-derived
        feature representations using a hybrid
        deep-learning regression model.
        """
    )

    st.markdown(
        "---"
    )

    col1, col2, col3 = st.columns(
        3
    )

    with col1:

        st.metric(
            "Test Subjects",
            "585"
        )

    with col2:

        st.metric(
            "MAE",
            "4.3485 years"
        )

    with col3:

        st.metric(
            "R² Score",
            "0.885"
        )

    st.markdown(
        "---"
    )

    st.subheader(
        "How NeuroAgeAI Works"
    )

    st.markdown(
        """
        **1. MRI Input**

        The system receives an MRI scan.

        **2. Deep Feature Representation**

        Swin3D and DenseNet3D feature
        representations are combined.

        **3. Hybrid Regression**

        The combined representation is passed
        through the improved brain-age regression
        model.

        **4. Brain Age Estimation**

        The model estimates the subject's
        brain age.

        **5. Brain Age Gap**

        Brain Age Gap is calculated as:

        **Predicted Brain Age − Chronological Age**

        **6. Result Interpretation**

        The Brain Age Gap is displayed as a
        numerical difference for research demonstration
        only; it is not a clinical score.
        """
    )

    st.warning(
        "NeuroAgeAI is a research prototype "
        "and is not a medical diagnostic system."
    )


# ============================================================
# UPLOAD MRI PAGE
# ============================================================

elif page == "Upload MRI":

    st.title(
        "📤 Upload MRI"
    )

    st.write(
        "Upload an MRI file for visualization. For the current saved-feature "
        "demonstration, its filename must match a subject with precomputed "
        "features. The uploaded MRI itself is not passed through the feature "
        "extractors to generate the prediction."
    )

    st.warning(
        "Research limitation: predictions use precomputed subject features, "
        "not features extracted from this uploaded scan. The subject-to-row "
        "alignment depends on the original CSV/feature-array ordering."
    )

    uploaded_file = st.file_uploader(
        "Choose MRI file",
        type=[
            "npy",
            "nii",
            "gz"
        ]
    )

    chronological_age = st.number_input(
        "Enter Chronological Age",
        min_value=0.0,
        max_value=120.0,
        value=20.0,
        step=0.1
    )

    if uploaded_file is not None:

        filename = uploaded_file.name

        # ----------------------------------------------------
        # SUBJECT ID
        # ----------------------------------------------------

        if filename.lower().endswith(
            ".nii.gz"
        ):

            subject_id = filename[
                :-7
            ]

        elif filename.lower().endswith(
            ".nii"
        ):

            subject_id = filename[
                :-4
            ]

        elif filename.lower().endswith(
            ".npy"
        ):

            subject_id = filename[
                :-4
            ]

        else:

            subject_id = os.path.splitext(
                filename
            )[0]

        st.info(
            f"Detected Subject ID: **{subject_id}**"
        )

        # ----------------------------------------------------
        # FIND SUBJECT
        # ----------------------------------------------------

        try:

            metadata = load_split_metadata()

            subject_data = (
                get_subject_features(
                    subject_id,
                    metadata
                )
            )

        except Exception as error:

            st.error(
                f"Could not load project features:\n\n{error}"
            )

            subject_data = None

        # ----------------------------------------------------
        # SUBJECT NOT FOUND
        # ----------------------------------------------------

        if subject_data is None:

            st.error(
                "This MRI subject was not found "
                "in the project's train, validation, "
                "or test feature mappings."
            )

            st.info(
                "For the current project demonstration, "
                "the uploaded MRI must correspond to a "
                "subject for which precomputed project "
                "features are available."
            )

        # ----------------------------------------------------
        # SUBJECT FOUND
        # ----------------------------------------------------

        else:

            combined_features, subject_info = (
                subject_data
            )

            st.success(
                "Subject found in "
                f"{subject_info['split']} split."
            )

            # ------------------------------------------------
            # LOAD MRI
            # ------------------------------------------------

            try:

                volume = load_mri_file(
                    uploaded_file
                )

                st.session_state.uploaded_volume = (
                    volume
                )

                st.session_state.uploaded_filename = (
                    filename
                )

                st.subheader(
                    "MRI Visualization"
                )

                figure = create_mri_figure(
                    volume
                )

                st.pyplot(
                    figure,
                    clear_figure=True
                )

            except Exception as error:

                st.error(
                    f"Could not display MRI:\n\n{error}"
                )

                volume = None

            # ------------------------------------------------
            # PREDICTION BUTTON
            # ------------------------------------------------

            if volume is not None:

                if st.button(
                    "🧠 Calculate Brain Age",
                    type="primary"
                ):

                    try:

                        # ------------------------------------
                        # MODEL PREDICTION
                        # ------------------------------------

                        raw_prediction = (
                            predict_brain_age(
                                combined_features
                            )
                        )

                        # Preserve the model's raw numeric output.
                        # Do not silently clamp or alter the prediction.
                        displayed_brain_age = raw_prediction

                        # ------------------------------------
                        # BAG
                        # ------------------------------------

                        bag = (
                            displayed_brain_age
                            - chronological_age
                        )

                        # ------------------------------------
                        # INTERPRETATION
                        # ------------------------------------

                        direction = describe_bag(bag)

                        # ------------------------------------
                        # SAVE RESULT
                        # ------------------------------------

                        st.session_state.prediction_result = {

                            "subject_id":
                                subject_id,

                            "chronological_age":
                                float(
                                    chronological_age
                                ),

                            "raw_prediction":
                                float(
                                    raw_prediction
                                ),

                            "brain_age":
                                float(
                                    displayed_brain_age
                                ),

                            "bag":
                                float(
                                    bag
                                ),

                            "direction":
                                direction,

                            "split":
                                subject_info[
                                    "split"
                                ]
                        }

                        st.success(
                            "Brain-age prediction completed successfully."
                        )

                        st.info(
                            "Open the **Results** page "
                            "to view the complete result."
                        )

                    except Exception as error:

                        st.error(
                            f"Prediction failed:\n\n{error}"
                        )


# ============================================================
# RESULTS PAGE
# ============================================================

elif page == "Results":

    st.title(
        "📊 Brain Age Results"
    )

    result = (
        st.session_state.prediction_result
    )

    if result is None:

        st.info(
            "No prediction is available yet. "
            "Go to **Upload MRI** first."
        )

    else:

        st.subheader(
            f"Subject: {result['subject_id']}"
        )

        # ----------------------------------------------------
        # MAIN METRICS
        # ----------------------------------------------------

        col1, col2, col3 = st.columns(
            3
        )

        with col1:

            st.metric(
                "Chronological Age",
                f"{result['chronological_age']:.1f} years"
            )

        with col2:

            st.metric(
                "Predicted Brain Age",
                f"{result['brain_age']:.1f} years"
            )

        with col3:

            st.metric(
                "Brain Age Gap",
                f"{result['bag']:+.1f} years"
            )

        st.markdown(
            "---"
        )

        # ----------------------------------------------------
        # INTERPRETATION
        # ----------------------------------------------------

        st.subheader("Brain Age Gap — descriptive result")
        st.write(result["direction"])
        st.caption(
            "This difference is not a validated clinical score and does not "
            "indicate the presence or absence of neurological disease."
        )

        st.markdown(
            "---"
        )

        # ----------------------------------------------------
        # MRI
        # ----------------------------------------------------

        st.subheader(
            "MRI Visualization"
        )

        volume = (
            st.session_state.uploaded_volume
        )

        if volume is not None:

            figure = create_mri_figure(
                volume
            )

            st.pyplot(
                figure,
                clear_figure=True
            )

        # ----------------------------------------------------
        # RECOMMENDATION
        # ----------------------------------------------------

        st.markdown(
            "---"
        )

        st.subheader(
            "Recommendation"
        )

        st.write(
            """
            Maintain regular physical activity,
            adequate sleep, balanced nutrition,
            and routine health monitoring.

            The Brain Age Gap is an AI-derived
            indicator and should not be interpreted
            as a diagnosis of disease.
            """
        )

        # ----------------------------------------------------
        # DISCLAIMER
        # ----------------------------------------------------

        st.warning(
            "NeuroAgeAI provides an AI-based brain-age "
            "estimate for research purposes. It is not "
            "a medical diagnosis."
        )

        # ----------------------------------------------------
        # TECHNICAL PERFORMANCE
        # ----------------------------------------------------

        st.markdown(
            "---"
        )

        st.subheader(
            "Model Performance"
        )

        p1, p2, p3 = st.columns(
            3
        )

        with p1:

            st.metric(
                "MAE",
                "4.3485 years"
            )

        with p2:

            st.metric(
                "RMSE",
                "6.8161 years"
            )

        with p3:

            st.metric(
                "R²",
                "0.885"
            )

        st.caption(
            "Performance evaluated on the "
            "held-out test set of 585 subjects."
        )


# ============================================================
# DOWNLOAD REPORT PAGE
# ============================================================

elif page == "Download Report":

    st.title(
        "📄 Download Report"
    )

    result = (
        st.session_state.prediction_result
    )

    if result is None:

        st.info(
            "Complete an MRI prediction first."
        )

    else:

        report = generate_report(
            result
        )

        st.text_area(
            "Report Preview",
            report,
            height=500
        )

        st.download_button(
            label="⬇️ Download Brain Age Report",
            data=report,
            file_name=(
                f"{result['subject_id']}"
                "_NeuroAgeAI_Report.txt"
            ),
            mime="text/plain",
            type="primary"
        )


# ============================================================
# ABOUT PAGE
# ============================================================

elif page == "About":

    st.title(
        "ℹ️ About NeuroAgeAI"
    )

    st.subheader(
        "Project Overview"
    )

    st.write(
        """
        NeuroAgeAI is a research prototype for
        MRI-based brain-age estimation.

        The system combines MRI preprocessing,
        Swin3D and DenseNet3D feature
        representations, hybrid feature fusion,
        and a brain-age regression model.
        """
    )

    st.markdown(
        "---"
    )

    st.subheader(
        "Verified Model Performance"
    )

    st.write(
        """
        The improved regression model was evaluated
        on a held-out test set containing 585 subjects.
        """
    )

    p1, p2, p3 = st.columns(
        3
    )

    with p1:

        st.metric(
            "MAE",
            "4.3485 years"
        )

    with p2:

        st.metric(
            "RMSE",
            "6.8161 years"
        )

    with p3:

        st.metric(
            "R²",
            "0.885"
        )

    st.markdown(
        "---"
    )

    st.subheader(
        "Important Limitation"
    )

    st.write(
        """
        The current application is a research
        demonstration using the project's available
        precomputed feature representations.

        The system has not been clinically validated.

        Brain Age Gap is a numerical model-derived
        difference, not a validated clinical score.
        The current app uses precomputed subject features
        and does not yet provide verified end-to-end
        inference from arbitrary uploaded MRI scans.
        """
    )

    st.markdown(
        "---"
    )

    st.caption(
        "NeuroAgeAI — Research Prototype"
    )