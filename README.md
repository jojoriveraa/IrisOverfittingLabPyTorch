# IrisOverfittingLabPyTorch

`IrisOverfittingLabPyTorch` is a small educational PyTorch project built to help you learn neural networks through controlled experiments on the Iris dataset.

The project is intentionally simple.

It is **not** trying to be production-grade machine learning.
It is trying to make the relationship between concepts and code easy to inspect.

Its main purpose is to help you explore questions like:

- What happens if I train for many more epochs?
- What happens if I turn dropout on or off?
- What happens if I use or remove weight decay?
- What happens if I enable early stopping?
- When does train performance improve more than test performance?

In other words: this project is designed to help you **experiment with overfitting and simple mitigation strategies** without changing Python code.

## Project structure

```text
IrisOverfittingLabPyTorch/
├── Iris.csv
├── README.md
├── config.json
├── requirements.txt
├── run.sh
└── train_iris.py
```

The key idea is that [`config.json`](/Users/jorgealbertoriveraibarra/github/labs/IrisOverfittingLabPyTorch/config.json) is the main control panel.

You should be able to switch learning scenarios on and off by editing configuration values, not by rewriting code.

## How to run

```bash
cd IrisOverfittingLabPyTorch
./run.sh
```

Manual run:

```bash
cd IrisOverfittingLabPyTorch
python3.12 -m venv venv
./venv/bin/python3 -m pip install -r requirements.txt
./venv/bin/python3 train_iris.py
```

## What this project prints

The script focuses on simple, beginner-friendly console output:

- dataset shapes
- train/test split sizes
- mean and standard deviation used for standardization
- model summary
- tensor shapes at the first training step
- train and test loss during training
- train and test accuracy during training
- final train loss and accuracy
- final test loss and accuracy
- a few sample predictions on the test set

There are intentionally **no plots**, **no confusion matrix**, and **no advanced ML dashboards** in the core workflow.

That is deliberate: the point here is to study the training loop and overfitting behavior without too many side topics.

## Dataset

The dataset file is local: [`Iris.csv`](/Users/jorgealbertoriveraibarra/github/labs/IrisOverfittingLabPyTorch/Iris.csv)

Expected columns:

- `Id`
- `SepalLengthCm`
- `SepalWidthCm`
- `PetalLengthCm`
- `PetalWidthCm`
- `Species`

The code ignores `Id`.

The 4 numeric flower measurements are used as input features.

`Species` is encoded into 3 classes:

- `Iris-setosa`
- `Iris-versicolor`
- `Iris-virginica`

## The learning problem

This is a **multiclass classification** problem.

That means:

- each example belongs to exactly one class
- there are more than two possible classes
- the network must output one score per class

This is why the final layer has **3 outputs**, not 1.

That is one of the main differences from the earlier binary fitness example.

## Read the code in this order

The main script is [`train_iris.py`](/Users/jorgealbertoriveraibarra/github/labs/IrisOverfittingLabPyTorch/train_iris.py).

The easiest way to study it is:

1. `load_config()`
2. `load_iris_csv()`
3. `train_test_split()`
4. `standardize_features()`
5. `IrisExperimentNet`
6. `evaluate_model()`
7. `main()`

That order follows the actual experiment flow.

## The configuration file is central

The project is built around [`config.json`](/Users/jorgealbertoriveraibarra/github/labs/IrisOverfittingLabPyTorch/config.json).

Example:

```json
{
  "seed": 42,
  "train_ratio": 0.8,
  "learning_rate": 0.01,
  "epochs": 200,
  "hidden_size": 16,
  "use_dropout": false,
  "dropout_probability": 0.2,
  "use_early_stopping": false,
  "early_stopping_patience": 20,
  "use_weight_decay": false,
  "weight_decay": 0.001,
  "print_every": 20
}
```

This lets you explore different behaviors without editing Python code.

### What each config option controls

- `seed`: makes the experiment reproducible
- `train_ratio`: how much of the dataset goes to training
- `learning_rate`: step size used by the optimizer
- `epochs`: how many passes through the training set to allow
- `hidden_size`: number of neurons in the hidden layer
- `use_dropout`: turn dropout on or off
- `dropout_probability`: how much hidden activation to drop during training
- `use_early_stopping`: turn early stopping on or off
- `early_stopping_patience`: how long to wait before stopping when test loss stops improving
- `use_weight_decay`: turn L2-style weight penalty on or off
- `weight_decay`: strength of that penalty
- `print_every`: how often to print progress

## Neural network concepts connected to the code

### Neuron

A neuron takes inputs, multiplies them by weights, adds a bias, and produces an output.

In simple math:

```text
z = w1*x1 + w2*x2 + ... + b
output = activation(z)
```

In PyTorch, we usually represent many neurons at once with `nn.Linear`.

In this project:

```python
self.hidden = nn.Linear(in_features=4, out_features=hidden_size)
self.output = nn.Linear(in_features=hidden_size, out_features=3)
```

That means:

- the hidden layer contains `hidden_size` neurons
- the output layer contains 3 neurons, one per Iris class

### Layer

A layer is a group of neurons operating at the same stage.

In this project:

- input layer: 4 flower measurements
- hidden layer: configurable number of neurons
- output layer: 3 logits

### Weights and bias

The learnable parameters live inside `nn.Linear`.

For example:

```python
model.hidden.weight
model.hidden.bias
model.output.weight
model.output.bias
```

Conceptually:

- **weights** control how strongly inputs influence a neuron
- **bias** lets the neuron shift its decision rule

This is where the actual learning happens.

The training loop is constantly trying to improve these tensors.

### Activation function

The hidden layer uses ReLU:

```python
self.relu = nn.ReLU()
```

And in the forward pass:

```python
x = self.hidden(x)
x = self.relu(x)
```

Why ReLU is used:

- it introduces non-linearity
- without a non-linear activation, multiple linear layers would collapse into a simpler linear model
- it is simple and usually trains well

### Forward pass

The model definition is:

```python
class IrisExperimentNet(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.hidden(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.output(x)
        return x
```

This is the **forward pass**.

It is the path from input features to output scores.

Step by step:

1. take standardized input features
2. compute hidden-layer linear combinations
3. apply ReLU
4. optionally apply dropout
5. produce the final output scores

Those final output scores are called **logits**.

### What logits are

Logits are raw class scores.

In this project, each example gets 3 logits:

- one for `Iris-setosa`
- one for `Iris-versicolor`
- one for `Iris-virginica`

The predicted class is the one with the highest logit.

That is why the code uses:

```python
predictions = torch.argmax(logits, dim=1)
```

### Why CrossEntropyLoss is used

The project uses:

```python
criterion = nn.CrossEntropyLoss()
```

Why:

- this is multiclass classification
- each flower belongs to exactly one class
- the model outputs 3 logits, one per class
- `CrossEntropyLoss` is the standard loss for that situation

### Why softmax matters, but is not used manually in `forward()`

Softmax is conceptually relevant because it turns logits into a probability distribution across classes.

But notice that the model does **not** apply softmax manually in `forward()`.

The training code is:

```python
logits = model(train_X)
loss = criterion(logits, train_y)
```

That is correct because:

- `CrossEntropyLoss` expects raw logits
- PyTorch internally handles the needed log-softmax computation in a numerically stable way

So the right mental model is:

- the network outputs logits
- softmax is conceptually important
- PyTorch handles the softmax-related math inside the loss during training

At the end of the script, softmax is used only to display a simple confidence score for sample predictions:

```python
test_probabilities = torch.softmax(final_test_metrics["logits"], dim=1)
```

That is for interpretation, not for training.

### Train/test split

The function `train_test_split()` shuffles the examples and splits them into:

- training data
- test data

Why this matters:

- the training set is where weights and bias are updated
- the test set is where we check generalization

If train performance becomes much better than test performance, that is a warning sign of **overfitting**.

### Standardization

The function `standardize_features()` computes:

```python
mean = train_X.mean(dim=0, keepdim=True)
std = train_X.std(dim=0, unbiased=False, keepdim=True)
train_X_standardized = (train_X - mean) / std
test_X_standardized = (test_X - mean) / std
```

Why standardization helps:

- input features can live on different numeric scales
- optimization usually behaves better when inputs are centered and scaled

Why the test set uses the training mean and std:

- we do not want to leak information from test into train

### What overfitting is

Overfitting means the model becomes too specialized to the training data.

In practical terms, one common sign is:

- train accuracy keeps improving
- test accuracy does not improve as much, or gets worse

This project is designed so you can intentionally create and reduce that behavior by changing config flags.

### Dropout

Dropout is configurable:

```python
self.dropout = (
    nn.Dropout(p=dropout_probability)
    if use_dropout
    else nn.Identity()
)
```

What dropout does:

- during training, it randomly zeros some hidden activations
- this makes the model depend less on particular hidden units
- that can reduce overfitting

Important conceptual detail:

- `model.train()` turns dropout behavior on
- `model.eval()` turns dropout behavior off

### Weight decay / L2

Weight decay is configured in the optimizer:

```python
optimizer = optim.Adam(
    model.parameters(),
    lr=float(config["learning_rate"]),
    weight_decay=(
        float(config["weight_decay"])
        if bool(config["use_weight_decay"])
        else 0.0
    ),
)
```

Conceptually, weight decay is a penalty for large weights.

Why it can help:

- it discourages the model from growing overly large parameter values
- that can reduce overfitting and make the model simpler

This project keeps it explicit so the learner can easily turn it on and off.

### Early stopping

Early stopping is also configurable.

In this project, it is intentionally implemented in a simple, readable way:

```python
if test_metrics["loss"] < best_test_loss:
    best_test_loss = float(test_metrics["loss"])
    best_epoch = epoch
    best_state = clone_state_dict(model)
    epochs_without_improvement = 0
else:
    epochs_without_improvement += 1
```

And then:

```python
if use_early_stopping and epochs_without_improvement >= patience:
    print(...)
    break
```

Conceptually, early stopping means:

- monitor a generalization signal over time
- if it stops improving for several epochs, stop training

This project monitors **test loss** for simplicity.

That is acceptable for a small educational lab, but in a more formal ML workflow you would usually separate:

- training set
- validation set
- test set

Here the simplification is deliberate, because the goal is clarity.

### Epochs

An epoch is one full pass over the training set.

This project makes epoch count configurable:

```json
"epochs": 200
```

You can also try very large values, such as `100000`, to intentionally explore overfitting behavior.

### What `loss.backward()` does conceptually

The training loop contains:

```python
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

`loss.backward()` means:

- start from the loss
- move backward through the computation graph
- apply the chain rule
- compute gradients for the trainable parameters

These gradients tell the model how each weight and bias should change to reduce loss.

### What `optimizer.step()` does conceptually

After gradients exist, `optimizer.step()` uses them to update the parameters.

Conceptually:

- read the gradients
- move the weights and bias in a direction that should reduce future loss

So:

- `loss.backward()` computes the learning signal
- `optimizer.step()` applies it

### What `model.train()` and `model.eval()` mean conceptually

The script uses both modes:

```python
model.train()
...
model.eval()
```

Why that matters:

- `model.train()` tells the model it is in training mode
- `model.eval()` tells the model it is in evaluation mode

In this project, the most visible consequence is dropout:

- in training mode, dropout is active
- in evaluation mode, dropout is disabled

That is why evaluation is done inside `evaluate_model()`.

## The main experiment loop

The heart of the project is:

```python
model.train()
logits = model(train_X)
loss = criterion(logits, train_y)

optimizer.zero_grad()
loss.backward()
optimizer.step()
```

That is the core neural network cycle:

1. forward pass
2. compute loss
3. compute gradients
4. update parameters

## Experiments to try

Because the configuration file is the main interface, you can compare runs by editing only [`config.json`](/Users/jorgealbertoriveraibarra/github/labs/IrisOverfittingLabPyTorch/config.json).

### Experiment 1: Baseline, weak regularization

Try:

```json
"use_dropout": false,
"use_early_stopping": false,
"use_weight_decay": false,
"epochs": 5000
```

This makes it easier to observe train/test divergence if it happens.

### Experiment 2: Add dropout

Try:

```json
"use_dropout": true,
"dropout_probability": 0.2
```

Watch whether the gap between train and test becomes smaller.

### Experiment 3: Add early stopping

Try:

```json
"use_early_stopping": true,
"early_stopping_patience": 30
```

Observe whether training stops before the maximum epoch count.

### Experiment 4: Add weight decay

Try:

```json
"use_weight_decay": true,
"weight_decay": 0.001
```

Watch whether it changes train/test behavior.

### Experiment 5: Compare low epochs vs huge epochs

Try comparing:

- `epochs = 20`
- `epochs = 200`
- `epochs = 100000`

That comparison helps build intuition about undertraining, sufficient training, and possible overfitting.

## Practical note

This project intentionally keeps evaluation simple.

It does not make confusion matrices, ROC curves, TensorBoard, precision/recall, or other diagnostics central to the workflow.

Those are useful topics, but they are not the focus here.

The focus here is:

- understanding the training loop
- understanding how configuration changes affect generalization
- learning how overfitting can appear and how simple mitigations can help

## Insights from controlled experiments

After running multiple configurations of this project (changing dropout, weight decay, early stopping, and number of epochs), some important patterns emerge.

These are especially valuable for building intuition.

### 1. Accuracy alone is not enough

In many runs, test accuracy stayed almost identical (e.g. ~0.96), even when the model behavior changed significantly.

However, test loss varied a lot.

This shows that:

- accuracy only measures correct vs incorrect predictions
- loss also captures **confidence and calibration**

A model can have the same accuracy but be much worse calibrated.

### 2. Overfitting can hide behind good accuracy

When training for a very large number of epochs (e.g. 100000), the model can reach:

- train loss ≈ 0.0
- train accuracy = 1.0

while test loss becomes very large.

This means:

- the model memorized the training set
- it became overconfident on its predictions
- generalization quality degraded, even if accuracy looks fine

### 3. Early stopping is extremely effective

When early stopping is enabled:

- training stops when test loss stops improving
- the best model (not the last one) is restored

This usually produces:

- higher test performance stability
- lower test loss
- less overfitting

Conceptually:

> early stopping prevents the model from entering the overfitting regime

### 4. Weight decay (L2) stabilizes learning

When weight decay is enabled:

- weights are penalized for growing too large
- the model becomes less extreme

This often leads to:

- slightly higher train loss
- better or more stable test loss

Conceptually:

> weight decay keeps the model "simple"

### 5. Dropout is not always enough by itself

In this small Iris setup:

- dropout alone did not prevent overfitting when training for too many epochs
- test loss could still grow significantly

This is because:

- the dataset is small
- the network is small
- the problem is relatively simple

Dropout tends to shine more in larger models and more complex datasets.

### 6. Too many epochs can hurt

Training longer is not always better.

After a certain point:

- train loss continues decreasing
- test loss starts increasing

This is a classic sign of overfitting.

### 7. Best practice takeaway

From these experiments, a strong default strategy is:

- use early stopping
- optionally combine with weight decay
- monitor test (or validation) loss, not just accuracy

---

These observations lead directly into one of the most important concepts in machine learning:

the **bias-variance tradeoff**, which explains _why_ these behaviors happen.
