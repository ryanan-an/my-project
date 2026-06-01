import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import (Conv1D, MaxPooling1D, LSTM, Dropout, Dense,
                                     Bidirectional, Input, Flatten, BatchNormalization,
                                     GlobalAveragePooling1D)
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.preprocessing import MinMaxScaler, RobustScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, mean_absolute_percentage_error
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings('ignore')
tf.random.set_seed(42)
np.random.seed(42)

wind = pd.read_csv('Wind Power.csv', skiprows=3)
wind = wind[['Local Date', 'Hour Number', 'Wind Generation (MW)']].rename(
    columns={'Local Date': 'date', 'Hour Number': 'hour', 'Wind Generation (MW)': 'Wind_Power'}
)
wind['datetime'] = pd.to_datetime(wind['date']) + pd.to_timedelta(wind['hour'] - 1, unit='h')
wind = wind.set_index('datetime')[['Wind_Power']].sort_index().drop_duplicates()

irr = pd.read_csv('DHI,DNI,GHI.csv', skiprows=2)
irr['datetime'] = pd.to_datetime(irr[['Year', 'Month', 'Day', 'Hour', 'Minute']])
irr = irr.set_index('datetime')
irr = irr[['Clearsky GHI', 'Clearsky DHI', 'Clearsky DNI']].rename(columns={
    'Clearsky GHI': 'GHI', 'Clearsky DHI': 'DHI', 'Clearsky DNI': 'DNI'
})

weather = pd.read_csv('Temp,Pre,WD,WS.csv', skiprows=2)
weather['datetime'] = pd.to_datetime(weather[['Year', 'Month', 'Day', 'Hour', 'Minute']])
weather = weather.set_index('datetime')
weather = weather[['Temperature', 'Pressure', 'Wind Direction', 'Wind Speed']].rename(columns={
    'Temperature': 'Temp', 'Pressure': 'Pre', 'Wind Direction': 'WD', 'Wind Speed': 'WS'
})

power = pd.read_csv('Solar data.csv')
power['datetime'] = pd.to_datetime(power['DateTime'])
power = power[power['Country'] == 'US'].copy()
power_hourly = power.set_index('datetime')['AC_Power'].rename('Solar_Power').to_frame()

df = irr.join(weather, how='inner').join(power_hourly, how='inner').join(wind, how='inner').reset_index()
df = df.sort_values('datetime').reset_index(drop=True)

print(f"Raw data shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")


def create_wind_features(data):
    data = data.copy()

    data['WS_cubed'] = data['WS'] ** 3
    data['WS_squared'] = data['WS'] ** 2
    data['WD_sin'] = np.sin(np.radians(data['WD']))
    data['WD_cos'] = np.cos(np.radians(data['WD']))
    data['air_density_proxy'] = data['Pre'] / (data['Temp'] + 273.15)
    data['power_density'] = data['air_density_proxy'] * data['WS_cubed']
    data['WS_log'] = np.log1p(data['WS'])
    data['turbulence_intensity'] = data['WS'].rolling(6, min_periods=1).std() / (data['WS'].rolling(6, min_periods=1).mean() + 1e-8)
    data['WS_WD_interact'] = data['WS'] * data['WD_sin']
    data['WS_temp_interact'] = data['WS'] * data['Temp']
    data['pressure_gradient'] = data['Pre'].diff(1).fillna(0)

    for window in [3, 6, 12, 24, 48]:
        data[f'WS_rolling_mean_{window}h'] = data['WS'].rolling(window, min_periods=1).mean()
        data[f'WS_rolling_std_{window}h'] = data['WS'].rolling(window, min_periods=1).std().fillna(0)
        data[f'WS_rolling_max_{window}h'] = data['WS'].rolling(window, min_periods=1).max()
        data[f'WS_rolling_min_{window}h'] = data['WS'].rolling(window, min_periods=1).min()
        data[f'Wind_Power_lag_{window}h'] = data['Wind_Power'].shift(window)
        data[f'Wind_Power_rolling_mean_{window}h'] = data['Wind_Power'].rolling(window, min_periods=1).mean()

    data['WS_diff_1h'] = data['WS'].diff(1).fillna(0)
    data['WS_diff_3h'] = data['WS'].diff(3).fillna(0)
    data['WS_diff_6h'] = data['WS'].diff(6).fillna(0)
    data['Temp_diff'] = data['Temp'].diff(1).fillna(0)
    data['Wind_Power_diff_1h'] = data['Wind_Power'].diff(1).fillna(0)
    data['Wind_Power_diff_3h'] = data['Wind_Power'].diff(3).fillna(0)

    data['WS_ema_6h'] = data['WS'].ewm(span=6, min_periods=1).mean()
    data['WS_ema_12h'] = data['WS'].ewm(span=12, min_periods=1).mean()
    data['WS_ema_24h'] = data['WS'].ewm(span=24, min_periods=1).mean()
    data['Wind_Power_ema_6h'] = data['Wind_Power'].ewm(span=6, min_periods=1).mean()
    data['Wind_Power_ema_12h'] = data['Wind_Power'].ewm(span=12, min_periods=1).mean()

    if 'datetime' in data.columns:
        data['hour_of_day'] = data['datetime'].dt.hour
        data['hour_sin'] = np.sin(2 * np.pi * data['hour_of_day'] / 24)
        data['hour_cos'] = np.cos(2 * np.pi * data['hour_of_day'] / 24)
        data['month'] = data['datetime'].dt.month
        data['month_sin'] = np.sin(2 * np.pi * data['month'] / 12)
        data['month_cos'] = np.cos(2 * np.pi * data['month'] / 12)
        data['day_of_year'] = data['datetime'].dt.dayofyear
        data['day_sin'] = np.sin(2 * np.pi * data['day_of_year'] / 365)
        data['day_cos'] = np.cos(2 * np.pi * data['day_of_year'] / 365)

    return data


def create_solar_features(data):
    data = data.copy()

    data['GHI_squared'] = data['GHI'] ** 2
    data['solar_total'] = data['GHI'] + data['DHI'] + data['DNI']

    for window in [3, 6, 12]:
        data[f'GHI_rolling_mean_{window}h'] = data['GHI'].rolling(window, min_periods=1).mean()
        data[f'Solar_Power_lag_{window}h'] = data['Solar_Power'].shift(window)

    if 'datetime' in data.columns:
        data['hour_of_day'] = data['datetime'].dt.hour
        data['hour_sin'] = np.sin(2 * np.pi * data['hour_of_day'] / 24)
        data['hour_cos'] = np.cos(2 * np.pi * data['hour_of_day'] / 24)
        data['month'] = data['datetime'].dt.month
        data['month_sin'] = np.sin(2 * np.pi * data['month'] / 12)
        data['month_cos'] = np.cos(2 * np.pi * data['month'] / 12)

    return data


df_wind = create_wind_features(df.copy())
df_solar = create_solar_features(df.copy())

wind_features = [
    'WS', 'WS_cubed', 'WS_squared', 'WS_log', 'WD_sin', 'WD_cos',
    'Temp', 'Pre', 'air_density_proxy', 'power_density',
    'turbulence_intensity', 'WS_WD_interact', 'WS_temp_interact', 'pressure_gradient',
    'WS_rolling_mean_3h', 'WS_rolling_mean_6h', 'WS_rolling_mean_12h', 'WS_rolling_mean_24h', 'WS_rolling_mean_48h',
    'WS_rolling_std_3h', 'WS_rolling_std_6h', 'WS_rolling_std_12h', 'WS_rolling_std_24h', 'WS_rolling_std_48h',
    'WS_rolling_max_3h', 'WS_rolling_max_6h', 'WS_rolling_max_12h', 'WS_rolling_max_24h', 'WS_rolling_max_48h',
    'WS_rolling_min_3h', 'WS_rolling_min_6h', 'WS_rolling_min_12h', 'WS_rolling_min_24h', 'WS_rolling_min_48h',
    'Wind_Power_lag_3h', 'Wind_Power_lag_6h', 'Wind_Power_lag_12h', 'Wind_Power_lag_24h', 'Wind_Power_lag_48h',
    'Wind_Power_rolling_mean_3h', 'Wind_Power_rolling_mean_6h', 'Wind_Power_rolling_mean_12h',
    'Wind_Power_rolling_mean_24h', 'Wind_Power_rolling_mean_48h',
    'WS_diff_1h', 'WS_diff_3h', 'WS_diff_6h', 'Temp_diff',
    'Wind_Power_diff_1h', 'Wind_Power_diff_3h',
    'WS_ema_6h', 'WS_ema_12h', 'WS_ema_24h',
    'Wind_Power_ema_6h', 'Wind_Power_ema_12h',
    'hour_sin', 'hour_cos', 'month_sin', 'month_cos', 'day_sin', 'day_cos',
    'Wind_Power'
]

solar_features = [
    'GHI', 'DHI', 'DNI', 'GHI_squared', 'solar_total',
    'Temp', 'Pre', 'WS',
    'GHI_rolling_mean_3h', 'GHI_rolling_mean_6h', 'GHI_rolling_mean_12h',
    'Solar_Power_lag_3h', 'Solar_Power_lag_6h', 'Solar_Power_lag_12h',
    'hour_sin', 'hour_cos', 'month_sin', 'month_cos',
    'Solar_Power'
]

wind_target = 'Wind_Power'
solar_target = 'Solar_Power'

df_wind = df_wind.dropna(subset=wind_features).reset_index(drop=True)
df_solar = df_solar.dropna(subset=solar_features).reset_index(drop=True)

print(f"\nWind data shape: {df_wind.shape}")
print(f"Solar data shape: {df_solar.shape}")


def remove_outliers_iqr(data, cols, multiplier=1.5):
    for col in cols:
        Q1 = data[col].quantile(0.25)
        Q3 = data[col].quantile(0.75)
        IQR = Q3 - Q1
        data = data[(data[col] >= Q1 - multiplier * IQR) & (data[col] <= Q3 + multiplier * IQR)]
    return data


WIND_WINDOW = 96
SOLAR_WINDOW = 168
HORIZON = 1
STRIDE = 1
BATCH_SIZE = 32
EPOCHS = 200


def prepare_data(df_input, feature_cols, target_col, window_size, remove_outlier_cols=None, iqr_mult=2.0):
    split_idx = int(len(df_input) * 0.8)
    train_df = df_input.iloc[:split_idx].copy()
    test_df = df_input.iloc[split_idx:].copy()

    train_df[feature_cols] = train_df[feature_cols].interpolate(method='linear', limit_direction='both')
    test_df[feature_cols] = test_df[feature_cols].interpolate(method='linear', limit_direction='both')

    if remove_outlier_cols:
        train_df = remove_outliers_iqr(train_df, remove_outlier_cols, multiplier=iqr_mult)

    scaler = RobustScaler()
    train_scaled = pd.DataFrame(scaler.fit_transform(train_df[feature_cols]), columns=feature_cols)
    test_scaled = pd.DataFrame(scaler.transform(test_df[feature_cols]), columns=feature_cols)

    target_idx = feature_cols.index(target_col)

    def create_sequences(data, window=window_size):
        X, y = [], []
        for i in range(0, len(data) - window - HORIZON + 1, STRIDE):
            X.append(data.iloc[i:i + window].values)
            y.append(data.iloc[i + window:i + window + HORIZON][target_col].values[0])
        return np.array(X), np.array(y)

    X_train, y_train = create_sequences(train_scaled)
    X_test, y_test = create_sequences(test_scaled)

    print(f"  X_train: {X_train.shape} | y_train: {y_train.shape}")
    print(f"  X_test:  {X_test.shape}  | y_test:  {y_test.shape}")

    return X_train, y_train, X_test, y_test, scaler, target_idx


print("\n" + "=" * 70)
print(" Preparing Wind Power Data")
print("=" * 70)
X_train_w, y_train_w, X_test_w, y_test_w, scaler_w, tidx_w = prepare_data(
    df_wind, wind_features, wind_target, WIND_WINDOW,
    remove_outlier_cols=['WS', 'Wind_Power'], iqr_mult=3.0
)

print("\n" + "=" * 70)
print(" Preparing Solar Power Data")
print("=" * 70)
X_train_s, y_train_s, X_test_s, y_test_s, scaler_s, tidx_s = prepare_data(
    df_solar, solar_features, solar_target, SOLAR_WINDOW,
    remove_outlier_cols=['GHI', 'Solar_Power'], iqr_mult=1.5
)


def build_wind_model(window_size, n_features):
    inp = Input(shape=(window_size, n_features))

    c1 = Conv1D(64, 3, activation='relu', padding='same')(inp)
    c1 = BatchNormalization()(c1)

    c2 = Conv1D(64, 7, activation='relu', padding='same')(inp)
    c2 = BatchNormalization()(c2)

    c3 = Conv1D(64, 13, activation='relu', padding='same')(inp)
    c3 = BatchNormalization()(c3)

    c4 = Conv1D(64, 25, activation='relu', padding='same')(inp)
    c4 = BatchNormalization()(c4)

    merged = tf.keras.layers.Concatenate(axis=-1)([c1, c2, c3, c4])
    merged = Conv1D(128, 3, activation='relu', padding='same')(merged)
    merged = BatchNormalization()(merged)
    merged = MaxPooling1D(pool_size=2)(merged)
    merged = Dropout(0.2)(merged)

    merged = Conv1D(64, 3, activation='relu', padding='same')(merged)
    merged = BatchNormalization()(merged)
    merged = MaxPooling1D(pool_size=2)(merged)
    merged = Dropout(0.2)(merged)

    lstm_out = Bidirectional(LSTM(128, return_sequences=True))(merged)
    lstm_out = Dropout(0.3)(lstm_out)
    lstm_out = Bidirectional(LSTM(64, return_sequences=True))(lstm_out)
    lstm_out = Dropout(0.3)(lstm_out)
    lstm_out = Bidirectional(LSTM(32, return_sequences=False))(lstm_out)

    x = Dense(128, activation='relu')(lstm_out)
    x = BatchNormalization()(x)
    x = Dropout(0.3)(x)
    x = Dense(64, activation='relu')(x)
    x = BatchNormalization()(x)
    x = Dropout(0.2)(x)
    x = Dense(32, activation='relu')(x)
    output = Dense(1, activation='linear')(x)

    model = Model(inputs=inp, outputs=output)
    return model


def build_solar_model(window_size, n_features):
    model = Sequential([
        Conv1D(32, 3, activation='relu', padding='valid', input_shape=(window_size, n_features)),
        BatchNormalization(),
        MaxPooling1D(2),
        Conv1D(64, 3, activation='relu', padding='valid'),
        BatchNormalization(),
        MaxPooling1D(2),
        LSTM(64, return_sequences=True),
        Dropout(0.3),
        LSTM(32, return_sequences=False),
        Dense(32, activation='relu'),
        Dropout(0.2),
        Dense(1, activation='linear')
    ])
    return model


print("\n" + "=" * 70)
print(" Training Wind Power Model")
print("=" * 70)

wind_model = build_wind_model(WIND_WINDOW, len(wind_features))
wind_model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0003),
    loss='huber',
    metrics=['mae']
)
wind_model.summary()

wind_callbacks = [
    EarlyStopping(monitor='val_loss', patience=40, restore_best_weights=True),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=12, min_lr=1e-7, verbose=1)
]

wind_history = wind_model.fit(
    X_train_w, y_train_w,
    validation_split=0.15,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=wind_callbacks,
    verbose=1
)

print("\n" + "=" * 70)
print(" Training Solar Power Model")
print("=" * 70)

solar_model = build_solar_model(SOLAR_WINDOW, len(solar_features))
solar_model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss='mse',
    metrics=['mae']
)
solar_model.summary()

solar_callbacks = [
    EarlyStopping(monitor='val_loss', patience=30, restore_best_weights=True),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=15, min_lr=1e-6)
]

solar_history = solar_model.fit(
    X_train_s, y_train_s,
    validation_split=0.1,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=solar_callbacks,
    verbose=1
)


def inverse_single_target(scaled_vals, scaler_obj, target_idx, num_features):
    temp = np.zeros((len(scaled_vals), num_features))
    temp[:, target_idx] = scaled_vals.flatten()
    inversed = scaler_obj.inverse_transform(temp)
    return inversed[:, target_idx]


def evaluate_model(model_obj, X_test, y_test, scaler_obj, target_idx, n_features, target_name):
    y_pred_scaled = model_obj.predict(X_test, verbose=0).flatten()

    y_true_orig = inverse_single_target(y_test.reshape(-1, 1), scaler_obj, target_idx, n_features)
    y_pred_orig = inverse_single_target(y_pred_scaled.reshape(-1, 1), scaler_obj, target_idx, n_features)

    non_zero = y_true_orig > 1e-3
    y_t = y_true_orig[non_zero]
    y_p = y_pred_orig[non_zero]

    mae = mean_absolute_error(y_t, y_p)
    rmse = np.sqrt(mean_squared_error(y_t, y_p))
    r2 = r2_score(y_t, y_p)
    mape = mean_absolute_percentage_error(y_t, y_p) * 100

    def smape(y_true, y_pred):
        return 100 * np.mean(2 * np.abs(y_true - y_pred) / (np.abs(y_true) + np.abs(y_pred) + 1e-8))

    smape_val = smape(y_t, y_p)

    print(f"\n{'=' * 60}")
    print(f"  {target_name} Prediction Evaluation Results")
    print(f"{'=' * 60}")
    print(f"  MAE  : {mae:.4f} MW")
    print(f"  RMSE : {rmse:.4f} MW")
    print(f"  R2   : {r2:.6f}")
    print(f"  MAPE : {mape:.2f}%")
    print(f"  SMAPE: {smape_val:.2f}%")

    return y_true_orig, y_pred_orig, {'MAE': mae, 'RMSE': rmse, 'R2': r2, 'MAPE': mape, 'SMAPE': smape_val}


y_true_wind, y_pred_wind, wind_metrics = evaluate_model(
    wind_model, X_test_w, y_test_w, scaler_w, tidx_w, len(wind_features), "Wind Power"
)

y_true_solar, y_pred_solar, solar_metrics = evaluate_model(
    solar_model, X_test_s, y_test_s, scaler_s, tidx_s, len(solar_features), "Solar Power"
)


def plot_predictions(y_true, y_pred, title, filename, display_len=168):
    fig, axes = plt.subplots(2, 1, figsize=(16, 10))

    n = min(display_len, len(y_true))

    ax = axes[0]
    ax.plot(y_true[:n], label='Actual', color='#2196F3', lw=2)
    ax.plot(y_pred[:n], label='Predicted', color='#FF5722', ls='--', lw=2)
    ax.fill_between(range(n),
                     y_pred[:n] * 0.9, y_pred[:n] * 1.1,
                     alpha=0.15, color='red', label='+-10% Band')
    ax.set_title(f'{title} - Actual vs Predicted', fontsize=14, fontweight='bold')
    ax.set_ylabel('Power (MW)')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)

    ax2 = axes[1]
    ax2.scatter(y_true, y_pred, alpha=0.3, s=10, color='#4CAF50')
    max_val = max(y_true.max(), y_pred.max())
    ax2.plot([0, max_val], [0, max_val], 'r--', lw=2, label='Perfect Prediction')
    ax2.set_xlabel('Actual (MW)')
    ax2.set_ylabel('Predicted (MW)')
    ax2.set_title(f'{title} - Scatter Plot', fontsize=14, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.show()


plot_predictions(y_true_wind, y_pred_wind, 'Wind Power (CNN-LSTM)', 'wind_prediction_improved.png')
plot_predictions(y_true_solar, y_pred_solar, 'Solar Power', 'solar_prediction.png')

fig, axes = plt.subplots(1, 2, figsize=(16, 5))

axes[0].plot(wind_history.history['loss'], label='Train Loss')
axes[0].plot(wind_history.history['val_loss'], label='Val Loss')
axes[0].set_title('Wind Model - Training Curve')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(solar_history.history['loss'], label='Train Loss')
axes[1].plot(solar_history.history['val_loss'], label='Val Loss')
axes[1].set_title('Solar Model - Training Curve')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('training_curves.png', dpi=300)
plt.show()

wind_model.save('Wind_Power_Model_Improved.h5')
solar_model.save('Solar_Power_Model.h5')
print("\nModels saved successfully")

comparison = pd.DataFrame({
    'Metric': ['MAE (MW)', 'RMSE (MW)', 'R2', 'MAPE (%)', 'SMAPE (%)'],
    'Wind Power': [wind_metrics['MAE'], wind_metrics['RMSE'], wind_metrics['R2'],
                   wind_metrics['MAPE'], wind_metrics['SMAPE']],
    'Solar Power': [solar_metrics['MAE'], solar_metrics['RMSE'], solar_metrics['R2'],
                    solar_metrics['MAPE'], solar_metrics['SMAPE']]
})
print("\n" + "=" * 70)
print(comparison.to_string(index=False))
print("=" * 70)