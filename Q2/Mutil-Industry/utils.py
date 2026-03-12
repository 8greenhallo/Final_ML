import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, LabelEncoder

def plot_results_and_metrics(predictions, actual_values, dates, industries, industry_names):

    # Plot industry-specific results
    plot_separate_industry_results_actual(predictions, actual_values, dates, industries, industry_names)
    plot_separate_industry_results(predictions, actual_values, dates, industries, industry_names)
    plot_prediction_distribution(predictions, actual_values, industries, industry_names)

    metrics = evaluate_by_industry(predictions, actual_values, industries, industry_names)
    summary_df = create_industry_summary(metrics)
    print("\nIndustry Performance Summary:")
    print(summary_df)

    plot_industry_comparison_metrics(metrics)

def plot_models_comparison(model_metrics, figsize=(15, 10)):
    """
    Plot comparison of different models using various metrics.

    Parameters:
    model_metrics: dict
        A dictionary with structure:
        {
            'model_name': {
                'R2': value,
                'RMSE': value,
                'MAE': value,
                'MAPE': value,
                'Directional_Accuracy': value
            }
        }
    figsize: tuple
        Figure size for the plot
    """
    metrics = ['R2', 'RMSE', 'MAE', 'MAPE', 'Directional_Accuracy']
    models = list(model_metrics.keys())
    n_metrics = len(metrics)
    n_models = len(models)

    fig, axes = plt.subplots(3, 2, figsize=figsize)
    fig.suptitle('Model Performance Comparison', fontsize=16, y=1.02)
    axes = axes.ravel()

    # Color palette for different models
    colors = plt.cm.Set3(np.linspace(0, 1, n_models))

    for idx, metric in enumerate(metrics):
        if idx < len(axes):  # Ensure we don't exceed available subplots
            ax = axes[idx]
            metric_values = [model_metrics[model][metric] for model in models]

            bars = ax.bar(models, metric_values, color=colors)
            ax.set_title(f'{metric} Comparison')
            ax.tick_params(axis='x', rotation=45)

            # Add value labels on top of each bar
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2., height,
                        f'{height:.3f}',
                        ha='center', va='bottom')

            # Customize y-axis format based on metric
            if metric == 'MAPE' or metric == 'Directional_Accuracy':
                ax.set_ylabel('Percentage (%)')
            elif metric == 'R2':
                ax.set_ylabel('R² Score')
            else:
                ax.set_ylabel('Error')

    # Remove extra subplot if we have one
    if len(metrics) < len(axes):
        fig.delaxes(axes[-1])

    plt.tight_layout()
    plt.show()
def plot_models_radar_comparison(model_metrics, figsize=(12, 8)):
    """
    Create a radar plot comparing different models across all metrics using actual values.

    Parameters:
    model_metrics: dict
        Dictionary containing metrics for each model
    figsize: tuple
        Figure size for the plot
    """
    metrics = ['R2', 'RMSE', 'MAE', 'MAPE', 'Directional_Accuracy']
    models = list(model_metrics.keys())

    # Set up the radar plot
    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False)
    angles = np.concatenate((angles, [angles[0]]))  # Complete the circle

    fig, ax = plt.subplots(figsize=figsize, subplot_kw=dict(projection='polar'))

    # Color palette
    colors = plt.cm.Set3(np.linspace(0, 1, len(models)))

    for idx, model in enumerate(models):
        values = [model_metrics[model][metric] for metric in metrics]
        values = np.concatenate((values, [values[0]]))  # Complete the circle

        ax.plot(angles, values, 'o-', linewidth=2, label=model, color=colors[idx])
        ax.fill(angles, values, alpha=0.25, color=colors[idx])

    # Set the labels
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metrics)

    # Add legend
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))

    plt.title('Model Performance Comparison', pad=20)
    plt.tight_layout()
    plt.show()

def plot_models_radar_comparison_nor(model_metrics, figsize=(12, 8)):
    """
    Create a radar plot comparing different models across all metrics.

    Parameters:
    model_metrics: dict
        Dictionary containing metrics for each model
    figsize: tuple
        Figure size for the plot
    """
    metrics = ['R2', 'RMSE', 'MAE', 'MAPE', 'Directional_Accuracy']
    models = list(model_metrics.keys())

    # Normalize metrics to 0-1 scale for radar plot
    normalized_metrics = {}
    for metric in metrics:
        values = [model_metrics[model][metric] for model in models]
        if metric == 'R2' or metric == 'Directional_Accuracy':
            # Higher is better for these metrics
            min_val = min(values)
            max_val = max(values)
            normalized_metrics[metric] = [(v - min_val) / (max_val - min_val) for v in values]
        else:
            # Lower is better for error metrics
            min_val = min(values)
            max_val = max(values)
            normalized_metrics[metric] = [1 - (v - min_val) / (max_val - min_val) for v in values]

    # Set up the radar plot
    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False)
    angles = np.concatenate((angles, [angles[0]]))  # Complete the circle

    fig, ax = plt.subplots(figsize=figsize, subplot_kw=dict(projection='polar'))

    # Color palette
    colors = plt.cm.Set3(np.linspace(0, 1, len(models)))

    for idx, model in enumerate(models):
        values = [normalized_metrics[metric][idx] for metric in metrics]
        values = np.concatenate((values, [values[0]]))  # Complete the circle

        ax.plot(angles, values, 'o-', linewidth=2, label=model, color=colors[idx])
        ax.fill(angles, values, alpha=0.25, color=colors[idx])

    # Set the labels
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metrics)

    # Add legend
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))

    plt.title('Model Performance Comparison (Normalized Metrics)', pad=20)
    plt.tight_layout()
    plt.show()

def create_models_summary(model_metrics):
    """
    Create a DataFrame summarizing all models' performance metrics.

    Parameters:
    model_metrics: dict
        Dictionary containing metrics for each model

    Returns:
    pd.DataFrame
        Summary DataFrame with all models and their metrics
    """
    summary_data = []

    for model_name, metrics in model_metrics.items():
        metrics_dict = {
            'Model': model_name,
            'R²': f"{metrics['R2']:.3f}",
            'RMSE': f"{metrics['RMSE']:.2f}",
            'MAE': f"{metrics['MAE']:.2f}",
            'MAPE (%)': f"{metrics['MAPE']:.2f}",
            'Directional Accuracy (%)': f"{metrics['Directional_Accuracy']:.2f}"
        }
        summary_data.append(metrics_dict)

    return pd.DataFrame(summary_data).set_index('Model')

def plot_industry_comparison_metrics(metrics_by_industry, selected_metrics=None, figsize=(15, 8)):
    if selected_metrics is None:
        selected_metrics = ['RMSE', 'MAE', 'MAPE', 'Directional_Accuracy']

    industries = list(metrics_by_industry.keys())
    n_metrics = len(selected_metrics)

    fig, axes = plt.subplots(n_metrics, 1, figsize=figsize)
    fig.suptitle('Performance Metrics by Industry', fontsize=14, y=1.02)

    for idx, metric in enumerate(selected_metrics):
        metric_values = [metrics[metric] for metrics in metrics_by_industry.values()]

        ax = axes[idx] if n_metrics > 1 else axes
        bars = ax.bar(industries, metric_values)
        ax.set_title(metric)
        ax.tick_params(axis='x', rotation=45)

        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2., height,
                    f'{height:.2f}',
                    ha='center', va='bottom')

    plt.tight_layout()
    plt.show()

def create_industry_summary(metrics_by_industry):
    summary_data = []

    for industry, metrics in metrics_by_industry.items():
        metrics_dict = {
            'Industry': industry,
            'Sample_Size': metrics['Sample_Size'],
            'RMSE': f"{metrics['RMSE']:.2f}",
            'MAE': f"{metrics['MAE']:.2f}",
            'MAPE (%)': f"{metrics['MAPE']:.2f}",
            'R2': f"{metrics['R2']:.3f}",
            'Directional Accuracy (%)': f"{metrics['Directional_Accuracy']:.2f}"
        }
        summary_data.append(metrics_dict)

    return pd.DataFrame(summary_data).set_index('Industry')

def evaluate_by_industry(predictions, actual_values, industries, industry_names=None):
    unique_industries = np.unique(industries)
    metrics_by_industry = {}

    for industry in unique_industries:
        mask = industries == industry
        industry_predictions = predictions[mask]
        industry_actuals = actual_values[mask]

        mse = mean_squared_error(industry_actuals, industry_predictions)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(industry_actuals, industry_predictions)
        r2 = r2_score(industry_actuals, industry_predictions)
        mape = np.mean(np.abs((industry_actuals - industry_predictions) / industry_actuals)) * 100

        actual_direction = np.sign(np.diff(industry_actuals))
        pred_direction = np.sign(np.diff(industry_predictions))
        directional_accuracy = np.mean(actual_direction == pred_direction) * 100

        industry_name = industry_names[industry] if industry_names else industry
        metrics_by_industry[industry_name] = {
            'MSE': mse,
            'RMSE': rmse,
            'MAE': mae,
            'R2': r2,
            'MAPE': mape,
            'Directional_Accuracy': directional_accuracy,
            'Sample_Size': len(industry_predictions)
        }

    return metrics_by_industry

def plot_prediction_distribution(predictions, actual_values, industries, industry_names=None):
    unique_industries = np.unique(industries)
    n_industries = len(unique_industries)

    n_cols = min(3, n_industries)
    n_rows = (n_industries + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5 * n_rows))
    fig.suptitle('Prediction Error Distribution by Industry', fontsize=14, y=1.02)

    if n_rows == 1 and n_cols == 1:
        axes = np.array([axes])
    elif n_rows == 1 or n_cols == 1:
        axes = axes.ravel()

    for idx, industry in enumerate(unique_industries):
        ax = axes[idx] if len(axes.shape) == 1 else axes[idx // n_cols, idx % n_cols]

        mask = industries == industry
        industry_predictions = predictions[mask]
        industry_actuals = actual_values[mask]
        errors = industry_predictions - industry_actuals

        sns.histplot(errors, kde=True, ax=ax)
        industry_name = industry_names[industry] if industry_names else industry
        ax.set_title(f'{industry_name}\nMean Error: {np.mean(errors):.2f}\nStd Error: {np.std(errors):.2f}')
        ax.set_xlabel('Prediction Error')

    if n_industries < len(axes.flat):
        for idx in range(n_industries, len(axes.flat)):
            fig.delaxes(axes.flat[idx])

    plt.tight_layout()
    plt.show()

def plot_separate_industry_results_actual(predictions, actual_values, dates, industries, industry_names):
    unique_industries = np.unique(industries)
    n_industries = len(unique_industries)

    n_cols = 2
    n_rows = (n_industries + n_cols - 1) // n_cols

    plt.figure(figsize=(20, 7 * n_rows))

    for idx, industry in enumerate(unique_industries):
        plt.subplot(n_rows, n_cols, idx + 1)

        mask = industries == industry
        industry_dates = dates[mask]
        industry_predictions = predictions[mask]
        industry_actuals = actual_values[mask]

        mse = mean_squared_error(industry_actuals, industry_predictions)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(industry_actuals, industry_predictions)
        r2 = r2_score(industry_actuals, industry_predictions)
        mape = np.mean(np.abs((industry_actuals - industry_predictions) / industry_actuals)) * 100

        plt.plot(industry_dates, industry_actuals,
                 label='Actual',
                 color='#2E86C1',
                 linewidth=2)

        plt.plot(industry_dates, industry_predictions,
                 label='Predicted',
                 color='#E74C3C',
                 linestyle='--',
                 linewidth=2)

        industry_name = industry_names[industry] if industry_names else industry
        plt.title(f'{industry_name}\nRMSE: {rmse:.2f}, MAE: {mae:.2f}, MAPE: {mape:.2f}%, R²: {r2:.3f}',
                  pad=20, fontsize=12)

        plt.xlabel('Date')
        plt.ylabel('Price USD ($)')
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.legend()
        plt.gcf().autofmt_xdate()

        plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))

    plt.tight_layout()
    plt.show()

def plot_separate_industry_results(predictions, actual_values, dates, industries, industry_names):
    unique_industries = np.unique(industries)
    n_industries = len(unique_industries)

    n_cols = 2
    n_rows = (n_industries + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, 7 * n_rows), sharex=True, sharey=True)
    axes = axes.flatten()  # Flatten the axes array for easier indexing

    for idx, industry in enumerate(unique_industries):
        ax = axes[idx]

        mask = industries == industry
        industry_dates = dates[mask]
        industry_predictions = predictions[mask]
        industry_actuals = actual_values[mask]

        mse = mean_squared_error(industry_actuals, industry_predictions)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(industry_actuals, industry_predictions)
        r2 = r2_score(industry_actuals, industry_predictions)
        mape = np.mean(np.abs((industry_actuals - industry_predictions) / industry_actuals)) * 100

        ax.plot(industry_dates, industry_actuals,
                label='Actual',
                color='#2E86C1',
                linewidth=2)

        ax.plot(industry_dates, industry_predictions,
                label='Predicted',
                color='#E74C3C',
                linestyle='--',
                linewidth=2)

        industry_name = industry_names[industry] if industry_names else industry
        ax.set_title(f'{industry_name}\nRMSE: {rmse:.2f}, MAE: {mae:.2f}, MAPE: {mape:.2f}%, R²: {r2:.3f}',
                     pad=20, fontsize=12)

        ax.set_xlabel('Date')
        ax.set_ylabel('Price USD ($)')
        ax.grid(True, linestyle='--', alpha=0.7)
        ax.legend()
        fig.autofmt_xdate()

        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))

        ax.set_ylim(0, 650)  # Set the y-axis limits from 0 to 650

    # Remove any unused subplots
    for idx in range(n_industries, n_rows * n_cols):
        fig.delaxes(axes[idx])

    fig.tight_layout()
    plt.show()

def plot_training_progress(train_losses, val_losses, model_name):
    """Plot training and validation losses over epochs."""
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Training Loss', color='#2E86C1', linewidth=2)
    plt.plot(val_losses, label='Validation Loss', color='#E74C3C', linewidth=2)
    plt.title(f'{model_name} Training Progress', pad=20)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()
    plt.show()


def plot_overfitting_analysis(train_losses, val_losses, model_name):
    """Create comprehensive plot to analyze overfitting."""
    plt.figure(figsize=(12, 8))

    # Calculate moving averages and confidence intervals
    window = 5
    train_ma = pd.Series(train_losses).rolling(window=window).mean()
    train_std = pd.Series(train_losses).rolling(window=window).std()
    val_ma = pd.Series(val_losses).rolling(window=window).mean()
    val_std = pd.Series(val_losses).rolling(window=window).std()
    epochs = range(len(train_losses))

    # Subplot 1: Loss curves with confidence intervals
    plt.subplot(2, 1, 1)
    plt.plot(epochs, train_ma, label='Training Loss (MA)', color='#2E86C1', linewidth=2)
    plt.fill_between(epochs, train_ma - train_std, train_ma + train_std,
                     alpha=0.2, color='#2E86C1')
    plt.plot(epochs, val_ma, label='Validation Loss (MA)', color='#E74C3C', linewidth=2)
    plt.fill_between(epochs, val_ma - val_std, val_ma + val_std,
                     alpha=0.2, color='#E74C3C')
    plt.title(f'{model_name} Loss Curves with Confidence Intervals', pad=20)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()

    # Subplot 2: Generalization gap
    plt.subplot(2, 1, 2)
    gap = np.array(val_losses) - np.array(train_losses)
    plt.plot(epochs, gap, label='Generalization Gap', color='#8E44AD', linewidth=2)
    plt.fill_between(epochs, np.zeros_like(gap), gap, alpha=0.2, color='#8E44AD')
    plt.axhline(y=0, color='k', linestyle='--', alpha=0.3)
    plt.title('Generalization Gap (Val Loss - Train Loss)', pad=20)
    plt.xlabel('Epoch')
    plt.ylabel('Gap')
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend()

    plt.tight_layout()
    plt.show()

def create_dataset(features, industries, targets):
    features_tensor = torch.FloatTensor(features)
    industries_tensor = torch.LongTensor(industries)
    targets_tensor = torch.FloatTensor(targets)
    return list(zip(features_tensor, industries_tensor, targets_tensor))

def calculate_rsi(data, periods=14):
    delta = data.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=periods).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=periods).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))

def calculate_macd(data, fast_period=12, slow_period=26, signal_period=9):
    exp1 = data.ewm(span=fast_period, adjust=False).mean()
    exp2 = data.ewm(span=slow_period, adjust=False).mean()
    macd = exp1 - exp2
    signal = macd.ewm(span=signal_period, adjust=False).mean()
    return macd, signal

def prepare_industry_data(df, window_size=5):
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date')

    label_encoder = LabelEncoder()
    df['Industry_Code'] = label_encoder.fit_transform(df['Industry_type'])
    industry_names = label_encoder.classes_

    df['MA5'] = df.groupby('Industry_type')['Close/Last'].transform(lambda x: x.rolling(window=5).mean())
    df['MA20'] = df.groupby('Industry_type')['Close/Last'].transform(lambda x: x.rolling(window=20).mean())
    df = df.dropna()

    features = ['Close/Last', 'Volume', 'Open', 'MA5', 'MA20', 'PPI', 'CPI', 'FEDFUNDS', 'Unemployment_Rate', 'GDP',
               'Month', 'DayOfWeek', 'DayOfMonth', 'WeekOfYear']

    X = df[features].values
    y = df['next_day_open_price'].values
    dates = df['Date']
    industries = df['Industry_Code'].values

    split_idx = int(len(df) * 0.8)

    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()

    train_data = (X[:split_idx], y[:split_idx], dates[:split_idx], industries[:split_idx])
    test_data = (X[split_idx:], y[split_idx:], dates[split_idx:], industries[split_idx:])

    X_train_scaled = scaler_X.fit_transform(train_data[0])
    X_test_scaled = scaler_X.transform(test_data[0])
    y_train_scaled = scaler_y.fit_transform(train_data[1].reshape(-1, 1)).ravel()
    y_test_scaled = scaler_y.transform(test_data[1].reshape(-1, 1)).ravel()

    return (X_train_scaled, X_test_scaled, y_train_scaled, y_test_scaled,
            scaler_X, scaler_y, train_data[2], test_data[2],
            train_data[3], test_data[3], industry_names,
            len(label_encoder.classes_))

def prepare_lstm_data(df, sequence_length=10):
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date')

    label_encoder = LabelEncoder()
    df['Industry_Code'] = label_encoder.fit_transform(df['Industry_type'])
    industry_names = label_encoder.classes_

    df['MA5'] = df.groupby('Industry_type')['Close/Last'].transform(lambda x: x.rolling(window=5).mean())
    df['MA20'] = df.groupby('Industry_type')['Close/Last'].transform(lambda x: x.rolling(window=20).mean())
    df['RSI'] = df.groupby('Industry_type')['Close/Last'].transform(
        lambda x: calculate_rsi(x, periods=14))
    df['MACD'] = df.groupby('Industry_type')['Close/Last'].transform(
        lambda x: calculate_macd(x)[0])
    df['MACD_Signal'] = df.groupby('Industry_type')['Close/Last'].transform(
        lambda x: calculate_macd(x)[1])

    df = df.dropna()

    features = ['Close/Last', 'Volume', 'Open', 'MA5', 'MA20', 'RSI', 'MACD',
               'MACD_Signal', 'PPI', 'CPI', 'FEDFUNDS', 'Unemployment_Rate',
               'GDP', 'Month', 'DayOfWeek', 'DayOfMonth', 'WeekOfYear']

    X = df[features].values
    y = df['next_day_open_price'].values
    dates = df['Date']
    industries = df['Industry_Code'].values

    split_idx = int(len(df) * 0.8)

    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()

    X_scaled = scaler_X.fit_transform(X)
    y_scaled = scaler_y.fit_transform(y.reshape(-1, 1)).ravel()

    X_train = X_scaled[:split_idx]
    X_test = X_scaled[split_idx:]
    y_train = y_scaled[:split_idx]
    y_test = y_scaled[split_idx:]
    industries_train = industries[:split_idx]
    industries_test = industries[split_idx:]
    dates_train = dates[:split_idx]
    dates_test = dates[split_idx:]

    return (X_train, X_test, y_train, y_test,
            scaler_X, scaler_y, dates_train, dates_test,
            industries_train, industries_test, industry_names,
            len(label_encoder.classes_))


def prepare_rnn_data(df, sequence_length=10):
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date')

    label_encoder = LabelEncoder()
    df['Industry_Code'] = label_encoder.fit_transform(df['Industry_type'])
    industry_names = label_encoder.classes_

    df['MA5'] = df.groupby('Industry_type')['Close/Last'].transform(lambda x: x.rolling(window=5).mean())
    df['MA20'] = df.groupby('Industry_type')['Close/Last'].transform(lambda x: x.rolling(window=20).mean())
    df = df.dropna()

    features = ['Close/Last', 'Volume', 'Open', 'MA5', 'MA20', 'PPI', 'CPI',
                'FEDFUNDS', 'Unemployment_Rate', 'GDP', 'Month', 'DayOfWeek',
                'DayOfMonth', 'WeekOfYear']

    X = df[features].values
    y = df['next_day_open_price'].values
    dates = df['Date']
    industries = df['Industry_Code'].values

    split_idx = int(len(df) * 0.8)

    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()

    X_scaled = scaler_X.fit_transform(X)
    y_scaled = scaler_y.fit_transform(y.reshape(-1, 1)).ravel()

    X_train = X_scaled[:split_idx]
    X_test = X_scaled[split_idx:]
    y_train = y_scaled[:split_idx]
    y_test = y_scaled[split_idx:]
    industries_train = industries[:split_idx]
    industries_test = industries[split_idx:]
    dates_train = dates[:split_idx]
    dates_test = dates[split_idx:]

    return (X_train, X_test, y_train, y_test,
            scaler_X, scaler_y, dates_train, dates_test,
            industries_train, industries_test, industry_names,
            len(label_encoder.classes_))


def prepare_hybrid_data(df, sequence_length):
    """
    Prepare data for hybrid model with daily predictions
    """
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date')

    label_encoder = LabelEncoder()
    df['Industry_Code'] = label_encoder.fit_transform(df['Industry_type'])
    industry_names = label_encoder.classes_

    # Calculate technical indicators
    df['MA5'] = df.groupby('Industry_type')['Close/Last'].transform(lambda x: x.rolling(window=5).mean())
    df['MA20'] = df.groupby('Industry_type')['Close/Last'].transform(lambda x: x.rolling(window=20).mean())
    df['RSI'] = df.groupby('Industry_type')['Close/Last'].transform(lambda x: calculate_rsi(x))
    macd, signal = zip(*df.groupby('Industry_type')['Close/Last'].apply(calculate_macd))

    df = df.dropna()

    features = ['Close/Last', 'Volume', 'Open', 'MA5', 'MA20', 'RSI','PPI', 'CPI', 'FEDFUNDS', 'Unemployment_Rate',
                'GDP', 'Month', 'DayOfWeek', 'DayOfMonth', 'WeekOfYear']

    X = df[features].values
    y = df['next_day_open_price'].values
    dates = df['Date'].values
    industries = df['Industry_Code'].values

    # Scale the features
    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()

    X_scaled = scaler_X.fit_transform(X)
    y_scaled = scaler_y.fit_transform(y.reshape(-1, 1)).ravel()

    # Split the data
    split_idx = int(len(df) * 0.8)

    X_train = X_scaled[:split_idx]
    X_test = X_scaled[split_idx:]
    y_train = y_scaled[:split_idx]
    y_test = y_scaled[split_idx:]
    dates_train = dates[:split_idx]
    dates_test = dates[split_idx:]
    industries_train = industries[:split_idx]
    industries_test = industries[split_idx:]

    return (X_train, X_test, y_train, y_test,
            scaler_X, scaler_y, dates_train, dates_test,
            industries_train, industries_test, industry_names,
            len(label_encoder.classes_))