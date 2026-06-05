import streamlit as st
import numpy as np
import plotly.graph_objects as go

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import log_loss, accuracy_score


st.title(" ML Control Panel ")

noise = st.sidebar.slider("Noise Level", 0.0, 1.0, 0.2)
sep = st.sidebar.slider("Class Separation", 0.5, 3.0, 1.5)

X, y = make_classification(
    n_samples=500,
    n_features=2,
    n_redundant=0,
    n_clusters_per_class=1,
    class_sep=sep,
    flip_y=noise,
    random_state=42
)

X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)

X_train = StandardScaler().fit_transform(X_train)
X_test = StandardScaler().fit_transform(X_test)


#MODEL
penalty = st.sidebar.selectbox("Penalty", ["l2", "l1", "elasticnet"])
alpha = st.sidebar.slider("Alpha (Regularization)", 0.00001, 1.0, 0.0001)
lr = st.sidebar.slider("Learning Rate (eta0)", 0.0001, 1.0, 0.01, 0.0001)

lr_schedule = st.sidebar.selectbox(
    "Learning Rate Schedule",
    ["constant", "optimal", "invscaling"]
)

class_weight = st.sidebar.selectbox("Class Weight", [None, "balanced"])

threshold = st.sidebar.slider("Decision Threshold", 0.0, 1.0, 0.5)


# TRAINING CONTROL 
epochs = st.sidebar.slider("Epochs", 1, 100, 20)
shuffle = st.sidebar.checkbox("Shuffle Data", True)
early_stop = st.sidebar.checkbox("Early Stopping", False)


# VISUAL CONTROL
res = st.sidebar.slider("Grid Resolution", 50, 200, 120)
show_misclassified = st.sidebar.checkbox("Show Misclassified Points", True)
use_prob = st.sidebar.checkbox("Use Probability Boundary", True)


model = SGDClassifier(
    loss="log_loss",
    penalty=penalty,
    alpha=alpha,
    learning_rate=lr_schedule,
    eta0=lr,
    class_weight=class_weight,
    random_state=42
)

loss_history = []

classes = np.unique(y_train)


# TRAIN
for epoch in range(epochs):

    if shuffle:
        idx = np.random.permutation(len(X_train))
        X_batch, y_batch = X_train[idx], y_train[idx]
    else:
        X_batch, y_batch = X_train, y_train

    if epoch == 0:
        model.partial_fit(X_batch, y_batch, classes=classes)
    else:
        model.partial_fit(X_batch, y_batch)

    probs = model.predict_proba(X_train)
    loss = log_loss(y_train, probs)
    loss_history.append(loss)

    if early_stop and len(loss_history) > 3:
        if loss_history[-1] > loss_history[-2]:
            break


#  GRID
x_min, x_max = X_train[:, 0].min() - 1, X_train[:, 0].max() + 1
y_min, y_max = X_train[:, 1].min() - 1, X_train[:, 1].max() + 1

xx, yy = np.meshgrid(
    np.linspace(x_min, x_max, res),
    np.linspace(y_min, y_max, res)
)

grid = np.c_[xx.ravel(), yy.ravel()]


#PREDICTION
if use_prob:
    Z = model.predict_proba(grid)[:, 1]
else:
    Z = model.predict(grid)

Z = Z.reshape(xx.shape)


# MISCLASSIFIED
pred_train = model.predict(X_train)
mis = pred_train != y_train


# PLOT 
fig = go.Figure()

fig.add_trace(go.Contour(
    z=Z,
    x=np.linspace(xx.min(), xx.max(), xx.shape[1]),
    y=np.linspace(yy.min(), yy.max(), yy.shape[0]),
    colorscale="RdBu",
    opacity=0.6,
    showscale=False
))

fig.add_trace(go.Scatter(
    x=X_train[:, 0],
    y=X_train[:, 1],
    mode="markers",
    marker=dict(
        color=y_train,
        size=8,
        colorscale="Viridis",
        line=dict(width=1, color="black")
    ),
    name="Data"
))

if show_misclassified:
    fig.add_trace(go.Scatter(
        x=X_train[mis, 0],
        y=X_train[mis, 1],
        mode="markers",
        marker=dict(color="red", size=10, symbol="x"),
        name="Misclassified"
    ))

fig.update_layout(height=600, title="🧠 ML Decision Surface Control Panel")

st.plotly_chart(fig, use_container_width=True)


#  LOSS 
st.subheader(" Loss Curve")
st.line_chart(loss_history)


#  METRICS
st.subheader(f"Accuracy: {accuracy_score(y_test, model.predict(X_test)):.2f}")