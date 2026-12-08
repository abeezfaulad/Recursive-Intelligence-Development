"""Train a small RID MLP on a generated two-class dataset."""
import numpy as np

from rid.nn import RIDModel

rng = np.random.default_rng(7)
class_a = rng.normal((-1.0, -1.0), 0.45, size=(300, 2))
class_b = rng.normal((1.0, 1.0), 0.45, size=(300, 2))
X = np.vstack((class_a, class_b))
y = np.concatenate((np.zeros(300, dtype=np.int64), np.ones(300, dtype=np.int64)))

order = rng.permutation(len(X))
X, y = X[order], y[order]
split = int(0.8 * len(X))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

model = RIDModel(input_dim=2, output_dim=2, hidden_dims=(32, 16), seed=7)
model.fit(X_train, y_train, epochs=40, batch_size=32, learning_rate=0.03)
print("Held-out metrics:", model.evaluate(X_test, y_test))
model.save("rid_classifier.rid")
