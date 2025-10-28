import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
from catboost import CatBoostRegressor
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, TensorDataset
from pytorch_tabnet.tab_model import TabNetRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from pytorch_tabular import TabularModel
from pytorch_tabular.models.ft_transformer.config import FTTransformerConfig
from pytorch_tabular.config import DataConfig, TrainerConfig, ExperimentConfig, OptimizerConfig
import time
from omegaconf import OmegaConf
#torch.load() in PyTorch 2.6+ now defaults to weights_only=True, for security reasons.
#But pytorch_tabular is trying to load the full model (including config), and that config uses omegaconf.DictConfig, which PyTorch now blocks by default unless explicitly allowed.
from torch.serialization import add_safe_globals
from omegaconf import DictConfig, ListConfig
from omegaconf.base import ContainerMetadata, Metadata
from typing import Any
from collections import defaultdict
from omegaconf.nodes import AnyNode
from interpret.glassbox import ExplainableBoostingRegressor
from sklearn.svm import SVR
from sklearn.pipeline import make_pipeline


import warnings
warnings.filterwarnings("ignore")

start_time = time.time()

# Load data
test = pd.read_csv(r"C:\Users\Steve\OneDrive\Documents\Zelestra AWS ML Challenge\1a513221-3-dataset\dataset\my testing data.csv")
train = pd.read_csv(r"C:\Users\Steve\OneDrive\Documents\Zelestra AWS ML Challenge\1a513221-3-dataset\dataset\my training data.csv")
X = train.drop(["id", "efficiency"], axis=1)
y = train["efficiency"]
test_ids = test["id"]
X_test = test.drop(["id"], axis=1)

# List of numeric columns to clean
columns_to_clean_alphanumeric = ['temperature', 'irradiance', 'humidity', 'panel_age', 'maintenance_count', 'soiling_ratio', 'voltage','current', 'module_temperature', 'cloud_coverage', 'wind_speed', 'pressure' ]
# Function to clean a column: converts to numeric, sets errors and zero values to NaN
def remove_alphanumeric(df, col):
    df[col] = pd.to_numeric(df[col], errors='coerce')  # invalid entries (like 'badval') become NaN
# Apply to both training and test sets
for col in columns_to_clean_alphanumeric:
    remove_alphanumeric(X, col)
    remove_alphanumeric(X_test, col)

columns_to_clean_zeros = ['module_temperature']
def remove_zeros(df, col):
    df[col] = df[col].replace(0, np.nan) # treat 0 as missing where not realistic
for col0 in columns_to_clean_zeros:
    remove_zeros(X,col0)
    remove_zeros(X_test, col0)

# Create separate copies for TabNet since TabNet inherently cannot handle missing Values and NaN
X_tabnet = X.copy()
X_test_tabnet = X_test.copy()

# Impute numerical columns (median)
num_cols = X_tabnet.select_dtypes(include=[np.number]).columns
for col in num_cols:
    median_val = X_tabnet[col].median()
    X_tabnet[col].fillna(median_val, inplace=True)
    X_test_tabnet[col].fillna(median_val, inplace=True)

# Impute categorical columns (with 'Unknown')
cat_cols = X_tabnet.select_dtypes(include=['object', 'category']).columns
for col in cat_cols:
    X_tabnet[col].fillna("Unknown", inplace=True)
    X_test_tabnet[col].fillna("Unknown", inplace=True)


'''
count_z = (train["module_temperature"] == 0).sum()
count_zt = (train["temperature"] == 0).sum()
print(count_z)
print(count_zt)

zero_mod_temp = train[train["module_temperature"] == 0]
print(zero_mod_temp[["temperature","id"]])

temp_great1 = train[train["installation_type"] == 0]
print(temp_great1[["id", "temperature"]])
'''
#DCN Base Learner

class DCNDataset(Dataset):
    def __init__(self, X, y=None):
        self.X = X.astype(np.float32)
        self.y = None if y is None else y.astype(np.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        if self.y is not None:
            return self.X[idx], self.y[idx]
        return self.X[idx]

class CrossLayer(nn.Module):
    def __init__(self, input_dim, num_layers):
        super().__init__()
        self.cross_layers = nn.ModuleList(
            [nn.Linear(input_dim, 1, bias=True) for _ in range(num_layers)]
        )

    def forward(self, x0):
        x = x0
        for layer in self.cross_layers:
            x = x0 * layer(x) + x
        return x

class DeepCrossNetworkRegressor(nn.Module):
    def __init__(self, input_dim, num_cross_layers=5, deep_layers=[256, 128, 64, 32]):
        super().__init__()
        self.cross = CrossLayer(input_dim, num_cross_layers)
        self.deep = nn.Sequential(
            nn.Linear(input_dim, deep_layers[0]),
            nn.ReLU(),
            nn.Linear(deep_layers[0], deep_layers[1]),
            nn.ReLU()
        )
        self.fc = nn.Linear(deep_layers[1] + input_dim, 1)

    def forward(self, x):
        cross_out = self.cross(x)
        deep_out = self.deep(x)
        combined = torch.cat([cross_out, deep_out], dim=1)
        return self.fc(combined).squeeze()

# --- Feature Engineering ---
def feature_engineering(df):
    df["temp_diff"] = df["temperature"] - df["module_temperature"]
    df["irradiance_efficiency"] = df["voltage"]*df["current"]/df["irradiance"]
    df["irradiance_norm"] = df["irradiance"]/df["module_temperature"]
    df["cleaned_irradiance"] = df["irradiance"] * (1 - df["soiling_ratio"])
    df["irradiance_through_clouds"] = df["irradiance"] * (1 - df["cloud_coverage"] / 100)
    df["temp_to_wind_ratio"] = df["temperature"] / (df["wind_speed"] + 1e-3)
    df["irradiance_by_pressure"] = df["irradiance"] / (df["pressure"] + 1e-3)
    df["inverse_maintenance"] = 1 / (df["maintenance_count"] + 1)
    df["cleanliness_adjusted_irradiance"] = df["irradiance"] * df["inverse_maintenance"]
    df["humidity_pressure_index"] = df["humidity"] / (df["pressure"] + 1e-3)
    df["voltage_current_ratio"] = df["voltage"] / (df["current"] + 1e-3)
    df["is_dual_axis"] = (df["installation_type"] == "dual-axis").astype(int)
    df["stress_index"] = df["irradiance"] * df["module_temperature"]
    df["has_error"] = df["error_code"].notnull().astype(int)


    return df
#Feature Engineering For the GBM Models
X = feature_engineering(X.copy())
X_test = feature_engineering(X_test.copy())

X_train = X.iloc[:-4000].copy()
y_train = y.iloc[:-4000].copy()

X_valid = X.iloc[-4000:].copy()
y_valid = y.iloc[-4000:].copy()

#Tabnet doesn't need feature engineered data
X_train_tabnet = X_tabnet.iloc[:-4000].copy()
y_train_tabnet = y.iloc[:-4000].copy()

X_valid_tabnet = X_tabnet.iloc[-4000:].copy()
y_valid_tabnet = y.iloc[-4000:].copy()

#MLP will do better with feature engineered data but also needs to handle the missing values
X_mlp = X_tabnet.copy()
X_test_mlp = X_test_tabnet.copy()
X_valid_mlp = X_mlp.iloc[-4000:].copy()

X_mlp_featureeng = feature_engineering(X_tabnet.copy())
X_test_mlp_featureeng = feature_engineering(X_test_tabnet.copy())
X_valid_mlp_featureeng = X_mlp_featureeng.iloc[-4000:].copy()

# Encode categoricals
X = pd.get_dummies(X, columns=["string_id", "error_code", "installation_type"])
X_test = pd.get_dummies(X_test, columns=["string_id", "error_code", "installation_type"])
X_valid = pd.get_dummies(X_valid, columns=["string_id", "error_code", "installation_type"])
# Align test set with training set
X_test = X_test.reindex(columns=X.columns, fill_value=0)

# Use label encoding for TabNet (so it can apply embeddings)
categorical_columns = ["string_id", "error_code", "installation_type"]

# Combine train+test for consistent encoding
for col in categorical_columns:
    le = LabelEncoder()
    combined_col = pd.concat([X_tabnet[col], X_test_tabnet[col], X_valid_tabnet[col]])
    le.fit(combined_col.astype(str))

    X_tabnet[col] = le.transform(X_tabnet[col].astype(str))
    X_test_tabnet[col] = le.transform(X_test_tabnet[col].astype(str))
    X_valid_tabnet[col] = le.transform(X_valid_tabnet[col].astype(str))

# Categorical column indices and dimensions for TabNet
cat_idxs = [X_tabnet.columns.get_loc(col) for col in categorical_columns]
cat_dims = [X_tabnet[col].nunique() for col in categorical_columns]

X_mlp = pd.get_dummies(X_mlp, columns = ["string_id", "error_code", "installation_type"])
X_valid_mlp = pd.get_dummies(X_valid_mlp, columns=['string_id', 'error_code', 'installation_type'])
X_valid_mlp = X_valid_mlp.reindex(columns=X_mlp.columns, fill_value=0)
X_test_mlp = pd.get_dummies(X_test_mlp, columns = ["string_id", "error_code", "installation_type"])
X_test_mlp = X_test_mlp.reindex(columns=X_mlp.columns, fill_value=0)

X_mlp_featureeng = pd.get_dummies(X_mlp_featureeng, columns = ["string_id", "error_code", "installation_type"])
X_valid_mlp_featureeng = pd.get_dummies(X_valid_mlp_featureeng, columns=['string_id', 'error_code', 'installation_type'])
X_valid_mlp_featureeng = X_valid_mlp_featureeng.reindex(columns=X_mlp_featureeng.columns, fill_value=0)
X_test_mlp_featureeng = pd.get_dummies(X_test_mlp_featureeng, columns = ["string_id", "error_code", "installation_type"])
X_test_mlp_featureeng = X_test_mlp_featureeng.reindex(columns=X_mlp_featureeng.columns, fill_value=0)

scaler = StandardScaler()
X_tabnet_scaled = scaler.fit_transform(X_mlp)
X_valid_scaled = scaler.transform(X_valid_mlp)
X_test_tabnet_scaled = scaler.transform(X_test_mlp)

scaler_featureeng = StandardScaler()
X_tabnet_scaled_featureeng = scaler_featureeng.fit_transform(X_mlp_featureeng)
X_valid_scaled_featureeng = scaler_featureeng.transform(X_valid_mlp_featureeng)
X_test_tabnet_scaled_featureeng = scaler_featureeng.transform(X_test_mlp_featureeng)

X_test_tensor = torch.tensor(X_test_tabnet_scaled, dtype=torch.float32)
test_dataset = TensorDataset(X_test_tensor)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# --- Models ---
lgb = LGBMRegressor(random_state=42)
xgb = XGBRegressor(random_state=42, verbosity=0)
cat = CatBoostRegressor(verbose=0, random_seed=42)
tabnet = TabNetRegressor(
    verbose=0,
    seed=42,
    cat_idxs=cat_idxs,
    cat_dims=cat_dims,
    cat_emb_dim=[5,4,4]  # 5 unique values for string_id, 4 unique values for error_code, 4 unique values for installation_type - including 'unknown' imputation
)

mlp = MLPRegressor(
    hidden_layer_sizes=(256, 128, 64, 32, 16),   # hidden layers
    activation='relu',              # Nonlinear activation
    solver='adam',                  # Optimizer
    alpha=1e-4,                     # L2 regularization
    learning_rate='adaptive',  # Slows learning when validation plateaus
    learning_rate_init= 0.001,
    max_iter=1000,
    early_stopping=True,           # Prevents overfitting
    random_state=42
)

# FT Transformer config
continuous_cols = X_tabnet.select_dtypes(include=[np.number]).columns.difference(categorical_columns).tolist()
data_config = DataConfig(
    target=["efficiency"],
    continuous_cols=continuous_cols,
    categorical_cols=categorical_columns,
    date_columns=[],  # If you have timestamp/date columns, list here
    encode_date_columns=True,
    validation_split=0.2,
    continuous_feature_transform="yeo-johnson",  # Try "yeo-johnson", "quantile_normal", "robust", etc.
    normalize_continuous_features=True,
    quantile_noise=0,
    num_workers=0,
    pin_memory=True,
    handle_unknown_categories=True,
    handle_missing_values=True,
    dataloader_kwargs={}
)

config = FTTransformerConfig(
    task="regression",
    head="LinearHead",
    head_config={"layers": ""},
    target_range=[(0.0,1.0)],
    embedding_dims=[
        (5, 3),  # string_id has 5 categories
        (4, 2),  # error_code has 4 categories
        (4, 2)  # installation_type has 3 categories
    ],  # Optional: list of tuples like [("col1", 32), ("col2", 16)]
    embedding_dropout=0.0,
    batch_norm_continuous_input=True,
    learning_rate=4.4220404688994115e-05,
    loss="MSELoss",
    metrics=["mean_squared_error"],
    metrics_prob_input=[False],
    metrics_params=[{}],  # Example: [0.0, 1.0] for bounded outputs
    virtual_batch_size=128,
    seed=42,
    input_embed_dim=32,
    embedding_initialization="kaiming_uniform",
    embedding_bias=True,
    share_embedding=False,
    share_embedding_strategy="fraction",
    shared_embedding_fraction=0.25,
    attn_feature_importance=True,
    num_heads=8,
    num_attn_blocks=6,
    transformer_head_dim=16,
    attn_dropout=0.1,
    add_norm_dropout=0.1,
    ff_dropout=0.1,
    ff_hidden_multiplier=4,
    transformer_activation="GEGLU"

)

trainer_config = TrainerConfig(
    batch_size=1024,
    data_aware_init_batch_size=2000,
    fast_dev_run=False,
    max_epochs=100,
    min_epochs=1,
    accelerator="auto",
    devices=-1,
    devices_list=-1,
    accumulate_grad_batches=1,
    auto_lr_find=False,
    auto_select_gpus=True,
    check_val_every_n_epoch=1,
    gradient_clip_val=0.0,
    overfit_batches=0.0,
    deterministic=False,
    profiler='simple',
    early_stopping="valid_loss",
    early_stopping_min_delta=0.001,
    early_stopping_mode="min",
    early_stopping_patience=10,
    early_stopping_kwargs={},
    checkpoints="valid_loss",
    checkpoints_path="saved_models",
    checkpoints_every_n_epochs=1,
    checkpoints_name="ft_transformer_chkp1",
    checkpoints_mode="min",
    checkpoints_save_top_k=1,
    checkpoints_kwargs={},
    load_best=True,
    track_grad_norm=-1,
    progress_bar="rich",
    precision=32,
    seed=42,
    trainer_kwargs={}

)

optimizer_config = OptimizerConfig(
    optimizer='AdamW',
    optimizer_params = {}
)

experiment_config = ExperimentConfig(
    project_name='stacked_model',
    log_target='tensorboard',
    log_logits=False,
    exp_log_freq=100
)

ft_model = TabularModel(
    data_config=data_config,
    model_config=config,
    trainer_config=trainer_config,
    optimizer_config=optimizer_config,
    experiment_config=experiment_config
)

ebm = ExplainableBoostingRegressor(random_state=42)




# K-fold
n_folds = 5
kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)

oof_preds_lgb = np.zeros(X.shape[0])
oof_preds_xgb = np.zeros(X.shape[0])
oof_preds_cat = np.zeros(X.shape[0])
oof_preds_tab = np.zeros(X.shape[0])
oof_preds_mlp = np.zeros(X.shape[0])
oof_preds_ft = np.zeros(X.shape[0])
oof_preds_ebm = np.zeros(X.shape[0])
oof_preds_dcn = np.zeros(X.shape[0])

test_preds_lgb = np.zeros(X_test.shape[0])
test_preds_xgb = np.zeros(X_test.shape[0])
test_preds_cat = np.zeros(X_test.shape[0])
test_preds_tab = np.zeros(X_test.shape[0])
test_preds_mlp = np.zeros(X_test.shape[0])
test_preds_ft = np.zeros(X_test.shape[0])
test_preds_ebm = np.zeros(X_test.shape[0])
test_preds_dcn = np.zeros(X_test.shape[0])

tab_valid = np.zeros(X_valid.shape[0])  # to hold average valid predictions
mlp_valid = np.zeros(X_valid.shape[0])
ft_valid = np.zeros(X_valid.shape[0])
ebm_valid = np.zeros(X_valid.shape[0])
dcn_valid = np.zeros(X_valid.shape[0])

# --- K-Fold Training ---
for train_idx, val_idx in kf.split(X):
    # Standard models
    X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
    y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]

    # For TabNet (imputed data)
    X_tr_tab, X_val_tab = X_tabnet.iloc[train_idx], X_tabnet.iloc[val_idx]
    y_tr_tab, y_val_tab = y.iloc[train_idx], y.iloc[val_idx]

    X_tr_mlp, X_val_mlp = X_tabnet_scaled[train_idx], X_tabnet_scaled[val_idx]
    y_tr_mlp, y_val_mlp = y.iloc[train_idx], y.iloc[val_idx]

    X_tr_mlp_featureeng, X_val_mlp_featureeng = X_tabnet_scaled_featureeng[train_idx], X_tabnet_scaled_featureeng[val_idx]
    y_tr_mlp, y_val_mlp = y.iloc[train_idx], y.iloc[val_idx]


    X_tr_tensor = torch.tensor(X_tr_mlp, dtype=torch.float32)
    y_tr_tensor = torch.tensor(y_tr_mlp.values, dtype=torch.float32).view(-1, 1)

    X_val_tensor = torch.tensor(X_val_mlp, dtype=torch.float32)
    y_val_tensor = torch.tensor(y_val_mlp.values, dtype=torch.float32).view(-1, 1)

    #we use .values for both y tensors because the x tensors already get converted in the form of a numpy array when they are passed through Standard Scaler

    train_dataset = TensorDataset(X_tr_tensor, y_tr_tensor)
    val_dataset = TensorDataset(X_val_tensor, y_val_tensor)

    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=128, shuffle=False)

    # DCN tRAINING, VALIDATION.AND TESTING
    # DCN setup with Early Stopping
    model_dcn = DeepCrossNetworkRegressor(input_dim=X_tr_mlp.shape[1])
    optimizer = torch.optim.Adam(model_dcn.parameters(), lr=1e-3)
    criterion = nn.MSELoss()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_dcn.to(device)

    best_val_loss = float('inf')
    patience = 20
    counter = 0

    for epoch in range(400):  # Slightly more than needed, early stop will kick in
        model_dcn.train()
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            preds = model_dcn(X_batch)
            loss = criterion(preds, y_batch)
            loss.backward()
            optimizer.step()

        # Validation Loss
        model_dcn.eval()
        val_losses = []
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                preds = model_dcn(X_batch)
                val_loss = criterion(preds, y_batch)
                val_losses.append(val_loss.item())

        avg_val_loss = np.mean(val_losses)
        print(f"Epoch {epoch + 1} - Val Loss: {avg_val_loss:.5f}")

        # Early stopping
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            counter = 0
            torch.save(model_dcn.state_dict(), "best_dcn.pt")
        else:
            counter += 1
            if counter >= patience:
                print("Early stopping triggered.")
                break

    # Load best model for this fold
    model_dcn.load_state_dict(torch.load("best_dcn.pt"))

    model_dcn.eval()
    val_preds = []
    with torch.no_grad():
        for X_batch, _ in val_loader:
            X_batch = X_batch.to(device)
            preds = model_dcn(X_batch)
            val_preds.append(preds.cpu().numpy())
    dcn_valid += np.concatenate(val_preds) / n_folds

    # Test
    test_preds = []
    with torch.no_grad():
        for ( X_batch,) in test_loader:
            X_batch = X_batch.to(device)
            preds = model_dcn(X_batch)
            test_preds.append(preds.cpu().numpy())
    test_preds_dcn += np.concatenate(test_preds) / n_folds

    # Store fold predictions
    oof_preds_dcn[val_idx] = dcn_valid

    # Train base models
    lgb.fit(X_tr, y_tr)
    xgb.fit(X_tr, y_tr)
    cat.fit(X_tr, y_tr)

    # Train TabNet
    tabnet.fit(
        X_train=X_tr_tab.values.astype(np.float32),
        y_train=y_tr_tab.values.reshape(-1, 1).astype(np.float32),
        eval_set=[(X_val_tab.values.astype(np.float32), y_val_tab.values.reshape(-1, 1).astype(np.float32))],
        eval_metric=['rmse'],
        max_epochs=200,
        patience=20,
        batch_size=1024,
        virtual_batch_size=128,
        compute_importance=False  # <-- disables post-training .explain()
    )

    mlp.fit(X_tr_mlp, y_tr_mlp)
    ebm.fit(X_tr,y_tr)

    # Create train and val dataframes with target
    train_df_ft = X_tabnet.iloc[train_idx].copy()
    val_df_ft = X_tabnet.iloc[val_idx].copy()
    train_df_ft["efficiency"] = y.iloc[train_idx].values
    val_df_ft["efficiency"] = y.iloc[val_idx].values

    add_safe_globals([DictConfig, ContainerMetadata, Metadata, ListConfig, Any, AnyNode, dict, list, int, defaultdict])
    ft_model.fit(train=train_df_ft, validation=val_df_ft)




    # OOF predictions
    oof_preds_lgb[val_idx] = lgb.predict(X_val)
    oof_preds_xgb[val_idx] = xgb.predict(X_val)
    oof_preds_cat[val_idx] = cat.predict(X_val)
    X_val_tab_np = X_val_tab.values.astype(np.float32)
    oof_preds_tab[val_idx] = tabnet.predict(X_val_tab_np).flatten()
    oof_preds_mlp[val_idx] = mlp.predict(X_val_mlp)
    oof_preds_ft[val_idx] = ft_model.predict(X_val_tab)["efficiency_prediction"].values
    oof_preds_ebm[val_idx] = ebm.predict(X_val)

    # For stacking validation
    lgb_valid = lgb.predict(X_valid)
    xgb_valid = xgb.predict(X_valid)
    cat_valid = cat.predict(X_valid)
    tab_valid += tabnet.predict(X_valid_tabnet.values.astype(np.float32)).flatten() / n_folds
    mlp_valid += mlp.predict(X_valid_scaled) / n_folds
    ft_valid += ft_model.predict(X_valid_tabnet)["efficiency_prediction"].values / n_folds
    ebm_valid += ebm.predict(X_valid) / n_folds

    # Test set predictions (average across folds)
    test_preds_lgb += lgb.predict(X_test) / n_folds
    test_preds_xgb += xgb.predict(X_test) / n_folds
    test_preds_cat += cat.predict(X_test) / n_folds
    test_preds_tab += tabnet.predict(X_test_tabnet.values.astype(np.float32)).flatten() / n_folds
    test_preds_mlp += mlp.predict(X_test_tabnet_scaled) / n_folds
    test_preds_ft += ft_model.predict(X_test_tabnet.copy())["efficiency_prediction"].values / n_folds
    test_preds_ebm += ebm.predict(X_test) / n_folds

# --- Meta Learner (Ridge) ---
stacked_train = np.vstack((oof_preds_lgb, oof_preds_xgb, oof_preds_cat, oof_preds_tab, oof_preds_mlp, oof_preds_ft, oof_preds_ebm, oof_preds_dcn )).T
X_valid_meta_features = np.vstack([lgb_valid, xgb_valid, cat_valid, tab_valid, mlp_valid, ft_valid, ebm_valid, dcn_valid]).T
stacked_test = np.vstack((test_preds_lgb, test_preds_xgb, test_preds_cat, test_preds_tab, test_preds_mlp, test_preds_ft, test_preds_ebm, test_preds_dcn)).T

meta_model = Ridge(alpha=1.0)
meta_model.fit(stacked_train, y)
final_preds = meta_model.predict(stacked_test)

# -- Validation
y_pred = meta_model.predict(X_valid_meta_features)
rmse = np.sqrt(mean_squared_error(y_valid, y_pred))
score = 100 * (1 - rmse)
print(f"Validation Score: {score:.4f}")

# --- Submission ---
submission = pd.DataFrame({
    "id": test_ids,
    "efficiency": final_preds
})
submission.to_csv("stacking_submission.csv", index=False)

print("Submission file created: stacking_submission.csv")

end_time = time.time()
total_time = end_time - start_time
print(total_time)
#best initial learning rate found = Learning rate set to 4.786300923226385e-05
#%%