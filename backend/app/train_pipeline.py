# train_pipeline.py
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from tensorflow.keras import layers, models, callbacks, optimizers
import keras_tuner as kt

def train_and_tune_model(df: pd.DataFrame):
    FEATURES = ["Open","High","Low","Volume","Sentiment"]
    TARGET = "NextClose"
    # Each label must come from the next observed trading session.
    df = df.sort_index().copy()
    if not df.index.is_unique or len(df) < 10:
        raise ValueError("Need at least ten distinct sessions")
    df[TARGET] = df["Close"].shift(-1)
    df = df.iloc[:-1]

    # Chronological split
    n   = len(df)
    i1  = int(0.6 * n)
    i2  = int(0.8 * n)
    train_df = df.iloc[:i1]
    valid_df = df.iloc[i1:i2]

    # Scale X
    scaler = StandardScaler().fit(train_df[FEATURES].values)
    X_train, y_train = scaler.transform(train_df[FEATURES].values), train_df[TARGET].values
    X_valid, y_valid = scaler.transform(valid_df[FEATURES].values), valid_df[TARGET].values

    # Early stopping
    es = callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

    # Build tuner model function
    def build_model(hp):
        nodes = hp.Choice('nodes',[8,16,32,64,128,256])
        drop  = hp.Choice('drop',[0.0,0.05,0.1,0.15,0.2,0.5])
        lr    = hp.Choice('lr',[1e-2,5e-3,1e-3,5e-4])
        m = models.Sequential([
            layers.Input(shape=(X_train.shape[1],)),
            layers.Dense(nodes, activation='relu'),
            layers.Dropout(drop),
            layers.Dense(nodes, activation='relu'),
            layers.Dropout(drop),
            layers.Dense(1)
        ])
        m.compile(optimizer=optimizers.Adam(learning_rate=lr), loss='mse')
        return m

    tuner = kt.BayesianOptimization(
        build_model,
        objective='val_loss',
        max_trials=20,
        overwrite=True,
        directory='tuner_dir',
        project_name='stock_price_nn'
    )

    tuner.search(
        X_train, y_train,
        validation_data=(X_valid, y_valid),
        epochs=100, batch_size=32,
        callbacks=[es], verbose=0
    )

    # retrieve best
    best_model = tuner.get_best_models(num_models=1)[0]
    return best_model, scaler
