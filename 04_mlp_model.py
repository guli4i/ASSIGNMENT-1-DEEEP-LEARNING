# Task 4: MLP intrusion detection model
#
# Code from the shared Colab notebook.
# Run after the data preparation and baseline cells
# in the same Colab session.
###

# Task 4: imports and data preparation for PyTorch

import random
import copy
import matplotlib.pyplot as plt

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

device = torch.device(
    'cuda' if torch.cuda.is_available() else 'cpu'
)

print('PyTorch version:', torch.__version__)
print('Device:', device)

# Convert the same preprocessed data to float32 for PyTorch
X_train_mlp = np.asarray(X_train, dtype=np.float32)
X_val_mlp = np.asarray(X_val, dtype=np.float32)

y_train_mlp = np.asarray(y_train, dtype=np.float32)
y_val_mlp = np.asarray(y_val, dtype=np.float32)

train_dataset = TensorDataset(
    torch.from_numpy(X_train_mlp),
    torch.from_numpy(y_train_mlp)
)

val_dataset = TensorDataset(
    torch.from_numpy(X_val_mlp),
    torch.from_numpy(y_val_mlp)
)

val_loader = DataLoader(
    val_dataset,
    batch_size=16384,
    shuffle=False
)

print('Training shape:', X_train_mlp.shape)
print('Validation shape:', X_val_mlp.shape)
##

# Task 4: MLP architecture

class IntrusionMLP(nn.Module):

    def __init__(self, n_features):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(n_features, 128),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.network(x).squeeze(1)


example_model = IntrusionMLP(X_train.shape[1])

number_of_parameters = sum(
    parameter.numel()
    for parameter in example_model.parameters()
)

print(example_model)
print('Number of parameters:', number_of_parameters)
##

# Task 4: training loop with early stopping

negative_count = int((y_train == 0).sum())
positive_count = int((y_train == 1).sum())

positive_weight_value = negative_count / positive_count

pos_weight = torch.tensor(
    [positive_weight_value],
    dtype=torch.float32,
    device=device
)

criterion = nn.BCEWithLogitsLoss(
    pos_weight=pos_weight
)

print('Benign training examples:', negative_count)
print('Attack training examples:', positive_count)
print('Positive class weight:', round(positive_weight_value, 4))


def train_mlp(seed, max_epochs=30, patience=4):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    generator = torch.Generator().manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=4096,
        shuffle=True,
        generator=generator
    )

    model = IntrusionMLP(X_train.shape[1]).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001,
        weight_decay=0.0001
    )

    history = []
    best_val_ap = -1
    best_state = None
    epochs_without_improvement = 0

    start_time = time.perf_counter()

    for epoch in range(1, max_epochs + 1):

        # Training
        model.train()
        training_loss_sum = 0.0

        for batch_X, batch_y in train_loader:
            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad()

            logits = model(batch_X)
            loss = criterion(logits, batch_y)

            loss.backward()
            optimizer.step()

            training_loss_sum += loss.item() * len(batch_y)

        training_loss = training_loss_sum / len(y_train)

        # Validation
        model.eval()
        validation_loss_sum = 0.0
        validation_probabilities = []

        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                batch_X = batch_X.to(device)
                batch_y = batch_y.to(device)

                logits = model(batch_X)
                loss = criterion(logits, batch_y)

                validation_loss_sum += loss.item() * len(batch_y)

                probabilities = torch.sigmoid(logits)
                validation_probabilities.append(
                    probabilities.cpu().numpy()
                )

        validation_loss = validation_loss_sum / len(y_val)

        validation_probabilities = np.concatenate(
            validation_probabilities
        )

        validation_ap = average_precision_score(
            y_val,
            validation_probabilities
        )

        history.append({
            'epoch': epoch,
            'train_loss': training_loss,
            'val_loss': validation_loss,
            'val_pr_auc': validation_ap
        })

        print(
            f'Seed {seed} | Epoch {epoch:02d} | '
            f'Train loss: {training_loss:.4f} | '
            f'Val loss: {validation_loss:.4f} | '
            f'Val PR-AUC: {validation_ap:.6f}'
        )

        # Early stopping uses validation PR-AUC only
        if validation_ap > best_val_ap + 1e-6:
            best_val_ap = validation_ap
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

            if epochs_without_improvement >= patience:
                print('Early stopping activated.')
                break

    training_time = time.perf_counter() - start_time

    # Restore and save the best checkpoint
    model.load_state_dict(best_state)

    torch.save(
        {
            'seed': seed,
            'state_dict': best_state,
            'best_validation_pr_auc': best_val_ap,
            'number_of_features': X_train.shape[1]
        },
        f'data/mlp_seed_{seed}.pt'
    )

    return model, pd.DataFrame(history), best_val_ap, training_time
##

# Task 4: run the final MLP configuration with three seeds

seeds = [42, 123, 2026]

seed_results = []
histories = {}

for seed in seeds:

    print('\n' + '=' * 50)
    print('Training MLP with seed:', seed)
    print('=' * 50)

    model, history, best_ap, elapsed = train_mlp(seed)

    histories[seed] = history

    best_epoch = int(
        history.loc[
            history['val_pr_auc'].idxmax(),
            'epoch'
        ]
    )

    seed_results.append({
        'Seed': seed,
        'Best validation PR-AUC': best_ap,
        'Best epoch': best_epoch,
        'Training time (seconds)': elapsed
    })

    del model
    gc.collect()


seed_table = pd.DataFrame(seed_results)

print('\nMLP results for three seeds:')
display(seed_table)

mean_ap = seed_table['Best validation PR-AUC'].mean()
std_ap = seed_table['Best validation PR-AUC'].std(ddof=1)

print('Mean validation PR-AUC:', mean_ap)
print('Standard deviation:', std_ap)
print(
    'Total time for three runs:',
    round(seed_table['Training time (seconds)'].sum(), 2),
    'seconds'
)
##

# Select the MLP checkpoint with the best validation PR-AUC

selected_seed = int(
    seed_table.loc[
        seed_table['Best validation PR-AUC'].idxmax(),
        'Seed'
    ]
)

mlp_train_time = float(
    seed_table.loc[
        seed_table['Seed'] == selected_seed,
        'Training time (seconds)'
    ].iloc[0]
)

checkpoint = torch.load(
    f'data/mlp_seed_{selected_seed}.pt',
    map_location=device,
    weights_only=False
)

mlp_final = IntrusionMLP(
    X_train.shape[1]
).to(device)

mlp_final.load_state_dict(checkpoint['state_dict'])
mlp_final.eval()

print('Selected seed:', selected_seed)
print(
    'Selected checkpoint validation PR-AUC:',
    checkpoint['best_validation_pr_auc']
)
print('Selected run training time:', mlp_train_time, 'seconds')

# Learning curves
history = histories[selected_seed]

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(
    history['epoch'],
    history['train_loss'],
    label='Training loss'
)

axes[0].plot(
    history['epoch'],
    history['val_loss'],
    label='Validation loss'
)

axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Weighted BCE loss')
axes[0].set_title('Training and validation loss')
axes[0].legend()

axes[1].plot(
    history['epoch'],
    history['val_pr_auc'],
    color='purple'
)

axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Validation PR-AUC')
axes[1].set_title('Validation PR-AUC per epoch')

plt.tight_layout()
plt.savefig('results/mlp_learning_curves.png', dpi=150)
plt.show()
##

