import numpy as np
import pytest
torch = pytest.importorskip("torch")
from rid.nn.interaction_net import RIDInteractionNet

def test_interaction_net_trains_and_predicts():
    rng = np.random.default_rng(5)
    x = rng.normal(size=(32, 4, 9)).astype("float32")
    y = (0.5*x[:, :, 0] - 0.3*x[:, :, 2] + 0.2*x[:, :, 6]).astype("float32")
    model = RIDInteractionNet(9, hidden_dim=32, context_dim=16, seed=4, device="cpu")
    history = model.fit(x[:24], y[:24], epochs=8, batch_size=8,
                        validation=(x[24:], y[24:]), patience=4)
    mean, std = model.predict(x[24:])
    assert history and mean.shape == std.shape == (8, 4)
    assert np.isfinite(mean).all() and (std > 0).all()

def test_bad_feature_shape_rejected():
    model = RIDInteractionNet(5, device="cpu")
    with pytest.raises(ValueError):
        model.predict(np.zeros((2, 3, 4), dtype="float32"))
