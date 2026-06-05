# 🧠 ML Decision Surface Control Panel

An interactive, research-grade machine learning visualizer built with **Streamlit**, **Scikit-learn**, and **Plotly**. Explore how SGD-based classifiers learn decision boundaries in real time — tweak hyperparameters, training settings, and visualizations all from a single control panel.

---

## 📸 Preview

> _Add a screenshot of your app here — `docs/preview.png`_

---

## ✨ Features

- **Live Decision Boundary Visualization** — watch the model's decision surface update as you tune parameters
- **Full Hyperparameter Control** — regularization penalty, alpha, learning rate, schedule, and class weighting
- **Synthetic Dataset Generation** — adjustable noise and class separation via `make_classification`
- **Training Diagnostics** — epoch-by-epoch loss curve with optional early stopping
- **Misclassification Overlay** — instantly see which points the model gets wrong
- **Probability vs Hard Boundary** — toggle between smooth probability contours and discrete class regions
- **Adjustable Grid Resolution** — balance visual fidelity vs render speed

---

## 🛠️ Tech Stack

| Layer | Library |
|---|---|
| UI / App Framework | [Streamlit](https://streamlit.io/) |
| ML / Training | [Scikit-learn](https://scikit-learn.org/) (`SGDClassifier`) |
| Visualization | [Plotly](https://plotly.com/python/) |
| Numerics | [NumPy](https://numpy.org/) |

---

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- pip

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/your-username/ml-control-panel.git
cd ml-control-panel

# 2. (Optional) Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # macOS/Linux
venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the app
streamlit run app.py
```

The app will open at `http://localhost:8501` in your browser.

---

## 📦 Requirements

```text
streamlit
numpy
plotly
scikit-learn
```

Or install directly:

```bash
pip install streamlit numpy plotly scikit-learn
```

---

## 🎛️ Control Panel Reference

### Data Controls
| Parameter | Description |
|---|---|
| **Noise Level** | Fraction of labels randomly flipped (`flip_y`) |
| **Class Separation** | Distance between class clusters (`class_sep`) |

### Model Controls
| Parameter | Description |
|---|---|
| **Penalty** | Regularization type: `l1`, `l2`, or `elasticnet` |
| **Alpha** | Regularization strength — higher = stronger regularization |
| **Learning Rate (eta0)** | Initial step size for gradient updates |
| **LR Schedule** | How learning rate evolves: `constant`, `optimal`, `invscaling` |
| **Class Weight** | `None` for standard training; `balanced` for imbalanced datasets |
| **Decision Threshold** | Probability cutoff for classifying as positive class |

### Training Controls
| Parameter | Description |
|---|---|
| **Epochs** | Number of full passes over training data |
| **Shuffle Data** | Randomize sample order each epoch |
| **Early Stopping** | Halt training if loss increases epoch-over-epoch |

### Visual Controls
| Parameter | Description |
|---|---|
| **Grid Resolution** | Mesh density for decision boundary rendering |
| **Show Misclassified** | Highlight incorrectly predicted training samples |
| **Use Probability Boundary** | Smooth probability contours vs. hard class regions |

---

## 📂 Project Structure

```
ml-control-panel/
├── app.py              # Main Streamlit application
├── requirements.txt    # Python dependencies
├── README.md           # Project documentation
└── docs/
    └── preview.png     # App screenshot (add your own)
```

---

## 🤝 Contributing

Contributions are welcome! Here's how to get involved:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/your-feature`)
3. Commit your changes (`git commit -m 'Add your feature'`)
4. Push to the branch (`git push origin feature/your-feature`)
5. Open a Pull Request

Please open an issue first for major changes to discuss what you'd like to change.

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).

---

## 🙏 Acknowledgements

- [Scikit-learn](https://scikit-learn.org/) for the `SGDClassifier` and dataset utilities
- [Streamlit](https://streamlit.io/) for making ML apps this easy to build
- [Plotly](https://plotly.com/) for interactive, publication-quality charts

---

<p align="center">
  Built with ❤️ for ML researchers and learners
</p>
