# Stroke Prediction Using Deep Learning 🧠

A deep learning project that predicts stroke risk based on patient health data using neural networks built with TensorFlow/Keras.

## 📋 Project Overview

This project implements a binary classification model to predict whether a patient is likely to experience a stroke based on various health indicators and demographic information. The model uses a deep neural network with batch normalization and dropout layers to handle the imbalanced nature of stroke data.

## 🎯 Features

- **Deep Neural Network Architecture**: Multi-layer perceptron with 128-64-32 neuron configuration
- **Advanced Regularization**: Implements batch normalization and dropout to prevent overfitting
- **Class Imbalance Handling**: Uses computed class weights to address the imbalanced dataset
- **Early Stopping**: Prevents overfitting with validation-based early stopping
- **Comprehensive Evaluation**: Includes accuracy, AUC, precision, recall, and confusion matrix analysis

## 📊 Dataset

The project uses the **Healthcare Dataset Stroke Data** with the following features:

### Input Features:
- **Demographics**: Gender, age, marital status, residence type
- **Health Indicators**: Hypertension, heart disease, average glucose level, BMI
- **Lifestyle**: Work type, smoking status

### Target Variable:
- **Stroke**: Binary indicator (0 = No Stroke, 1 = Stroke)

## 🏗️ Model Architecture

```
Input Layer (10 features)
    ↓
Dense Layer (128 neurons, ReLU)
    ↓
Batch Normalization
    ↓
Dropout (30%)
    ↓
Dense Layer (64 neurons, ReLU)
    ↓
Batch Normalization
    ↓
Dropout (20%)
    ↓
Dense Layer (32 neurons, ReLU)
    ↓
Output Layer (1 neuron, Sigmoid)
```

**Total Parameters**: 12,545 (49.00 KB)
- Trainable: 12,161 (47.50 KB)
- Non-trainable: 384 (1.50 KB)

## 🛠️ Technologies Used

- **Python 3.10+**
- **TensorFlow/Keras** - Deep learning framework
- **PyTorch** - Additional deep learning support
- **scikit-learn** - Data preprocessing and evaluation
- **Pandas** - Data manipulation
- **NumPy** - Numerical operations
- **Matplotlib & Seaborn** - Visualization
- **Google Colab** - GPU-accelerated training

## 📈 Model Performance

- **Test Accuracy**: ~73.5%
- **Test AUC**: ~0.82
- **Early Stopping**: Achieved at Epoch 4 with validation monitoring

### Classification Metrics:
```
              precision    recall  f1-score   support
No Stroke        0.98      0.74      0.84       729
Stroke           0.13      0.74      0.22        38
```

## 🚀 Getting Started

### Prerequisites

```bash
pip install torch torchvision
pip install tensorflow
pip install pandas numpy scikit-learn matplotlib seaborn
```

### Running the Project

1. Clone the repository:
```bash
git clone https://github.com/mann-127/stroke-prediction.git
cd stroke-prediction
```

2. Open the Jupyter notebook:
```bash
jupyter notebook model.ipynb
```

3. Run all cells to:
   - Load and preprocess the data
   - Train the neural network
   - Evaluate model performance
   - Visualize results

## 📁 Project Structure

```
stroke-prediction/
├── model.ipynb                          # Main Jupyter notebook
├── healthcare-dataset-stroke-data 2.csv # Dataset
├── LICENSE                              # MIT License
└── README.md                            # Project documentation
```

## 🔍 Key Implementation Details

### Data Preprocessing
- Missing BMI values imputed using median strategy
- Categorical features encoded using LabelEncoder
- Features standardized using StandardScaler
- Train/Validation/Test split: 70/15/15

### Training Strategy
- **Optimizer**: Adam
- **Loss Function**: Binary Cross-Entropy
- **Class Weights**: Computed to handle imbalanced data
- **Batch Size**: 64
- **Max Epochs**: 100 (with early stopping)
- **Callbacks**: Early stopping with 10-epoch patience

## 📊 Visualizations

The notebook includes:
- Training/Validation Loss curves
- Training/Validation AUC curves
- Confusion Matrix Heatmap
- Classification metrics

## 🤝 Contributing

Contributions are welcome! Feel free to:
- Report bugs
- Suggest new features
- Submit pull requests

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👤 Author

**mann-127**
- GitHub: [@mann-127](https://github.com/mann-127)

## 🙏 Acknowledgments

- Healthcare dataset from Kaggle/UCI Machine Learning Repository
- TensorFlow and scikit-learn communities for excellent documentation

---

⭐ Star this repository if you find it helpful!
