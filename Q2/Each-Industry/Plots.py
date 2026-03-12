import matplotlib.pyplot as plt

# Visualization Functions
def plot_training_curves(train_losses, val_losses, title):
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Training Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.title(f'{title} - Training and Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.show()


def plot_predictions(predictions, actuals, dates, title):
    plt.figure(figsize=(12, 6))
    plt.plot(dates, actuals, label='Actual', color='blue')
    plt.plot(dates, predictions, label='Predicted', color='red', linestyle='--')
    plt.title(f'{title} - Actual vs Predicted Stock Prices')
    plt.xlabel('Date')
    plt.ylabel('Price ($)')
    plt.legend()
    plt.grid(True)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


def plot_model_comparison(predictions_dict, metrics_dict):
    # Plot all predictions together
    plt.figure(figsize=(15, 8))

    # Plot predictions from each model
    colors = ['red', 'green', 'blue', 'purple', 'orange']
    for (model_name, predictions), color in zip(predictions_dict.items(), colors):
        plt.plot(predictions, label=f'{model_name}', linestyle='--', alpha=0.7, color=color)

    plt.title('Model Predictions Comparison')
    plt.xlabel('Time Steps')
    plt.ylabel('Stock Price ($)')
    plt.legend()
    plt.grid(True)
    plt.show()

    # Plot metrics comparison
    metrics = ['RMSE', 'MAE', 'MAPE', 'R2', 'Directional_Accuracy']
    models = list(metrics_dict.keys())

    fig, axes = plt.subplots(3, 2, figsize=(15, 18))
    fig.suptitle('Model Performance Metrics Comparison', fontsize=16)
    axes = axes.ravel()

    for idx, metric in enumerate(metrics):
        if idx < len(axes):
            ax = axes[idx]
            values = [metrics_dict[model][metric] for model in models]

            bars = ax.bar(models, values)
            ax.set_title(f'{metric}')
            ax.tick_params(axis='x', rotation=45)

            # Add value labels on bars
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2., height,
                        f'{height:.2f}',
                        ha='center', va='bottom')

    if len(metrics) < len(axes):
        fig.delaxes(axes[-1])

    plt.tight_layout()
    plt.show()






# Visualization Functions
def plot_training_curves(train_losses, val_losses, title):
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Training Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.title(f'{title} - Training and Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.show()


def plot_predictions(predictions, actuals, dates, title):
    plt.figure(figsize=(12, 6))
    plt.plot(dates, actuals, label='Actual', color='blue')
    plt.plot(dates, predictions, label='Predicted', color='red', linestyle='--')
    plt.title(f'{title} - Actual vs Predicted Stock Prices')
    plt.xlabel('Date')
    plt.ylabel('Price ($)')
    plt.legend()
    plt.grid(True)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


def plot_model_comparison(predictions_dict, metrics_dict):
    # Plot all predictions together
    plt.figure(figsize=(15, 8))

    # Plot predictions from each model
    colors = ['red', 'green', 'blue', 'purple', 'orange']
    for (model_name, predictions), color in zip(predictions_dict.items(), colors):
        plt.plot(predictions, label=f'{model_name}', linestyle='--', alpha=0.7, color=color)

    plt.title('Model Predictions Comparison')
    plt.xlabel('Time Steps')
    plt.ylabel('Stock Price ($)')
    plt.legend()
    plt.grid(True)
    plt.show()

    # Plot metrics comparison
    metrics = ['RMSE', 'MAE', 'MAPE', 'R2', 'Directional_Accuracy']
    models = list(metrics_dict.keys())

    fig, axes = plt.subplots(3, 2, figsize=(15, 18))
    fig.suptitle('Model Performance Metrics Comparison', fontsize=16)
    axes = axes.ravel()

    for idx, metric in enumerate(metrics):
        if idx < len(axes):
            ax = axes[idx]
            values = [metrics_dict[model][metric] for model in models]

            bars = ax.bar(models, values)
            ax.set_title(f'{metric}')
            ax.tick_params(axis='x', rotation=45)

            # Add value labels on bars
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2., height,
                        f'{height:.2f}',
                        ha='center', va='bottom')

    if len(metrics) < len(axes):
        fig.delaxes(axes[-1])

    plt.tight_layout()
    plt.show()


def plot_residuals(predictions, actual_values, y_range=None):
    residuals = predictions - actual_values

    plt.figure(figsize=(10, 6))
    plt.scatter(predictions, residuals, color='blue', alpha=0.5, label='Residuals')
    plt.xlabel('Predicted Value')
    plt.ylabel('Residual')
    plt.title('Residual Plot')
    plt.axhline(y=0, color='red', linestyle='-', linewidth=1)

    if y_range is not None:
        plt.ylim(y_range)

    plt.legend()
    plt.grid(True)
    plt.show()
