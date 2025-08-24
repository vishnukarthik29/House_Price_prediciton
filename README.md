# 🏠 Housing Price Prediction App

A comprehensive machine learning web application built with Streamlit for predicting house prices based on various property features.

![Python](https://img.shields.io/badge/python-v3.8+-blue.svg)
![Streamlit](https://img.shields.io/badge/streamlit-v1.28.0-red.svg)
![Scikit-learn](https://img.shields.io/badge/scikit--learn-v1.3.0-orange.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

## 🌟 Features

- **📊 Interactive Data Exploration** - Comprehensive dataset overview with visualizations
- **🤖 Multiple ML Models** - Random Forest, Gradient Boosting, and Linear Regression
- **📈 Model Comparison** - Side-by-side performance analysis
- **🏡 Real-time Predictions** - User-friendly interface for price estimation
- **📥 Model Export** - Download trained models for external use
- **📱 Responsive Design** - Works on desktop and mobile devices

## 🚀 Quick Start

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Installation

1. **Clone the repository**
   ```bash
   git clone <your-repo-url>
   cd housing-price-predictor
   ```

2. **Create virtual environment** (recommended)
   ```bash
   python -m venv housing_env
   
   # Activate virtual environment:
   # Windows:
   housing_env\Scripts\activate
   # Mac/Linux:
   source housing_env/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the application**
   ```bash
   streamlit run app.py
   ```

5. **Open in browser**
   - The app will automatically open at `http://localhost:8501`
   - If not, manually navigate to the URL shown in the terminal

## 📁 Project Structure

```
housing-price-predictor/
├── app.py                 # Main Streamlit application
├── requirements.txt       # Python dependencies
├── Housing.csv           # Dataset (545 rows, 13 columns)
├── .gitignore            # Git ignore file
├── README.md             # This file
└── models/               # Saved models directory (created after training)
```

## 📊 Dataset Information

The housing dataset contains **545 records** with the following features:

### Numerical Features:
- `price` - House price (target variable)
- `area` - Area in square feet
- `bedrooms` - Number of bedrooms
- `bathrooms` - Number of bathrooms
- `stories` - Number of stories
- `parking` - Number of parking spaces

### Categorical Features:
- `mainroad` - Main road access (yes/no)
- `guestroom` - Guest room availability (yes/no)
- `basement` - Basement availability (yes/no)
- `hotwaterheating` - Hot water heating (yes/no)
- `airconditioning` - Air conditioning (yes/no)
- `prefarea` - Preferred area location (yes/no)
- `furnishingstatus` - Furnishing status (furnished/semi-furnished/unfurnished)

## 🤖 Machine Learning Models

The app implements three different regression algorithms:

1. **Random Forest Regressor**
   - Ensemble method using multiple decision trees
   - Excellent for handling mixed data types
   - Provides feature importance rankings

2. **Gradient Boosting Regressor**
   - Sequential ensemble method
   - Often achieves high accuracy
   - Good for complex feature relationships

3. **Linear Regression**
   - Simple baseline model
   - Fast training and prediction
   - Interpretable coefficients

### Model Evaluation Metrics:
- **R² Score** - Coefficient of determination (higher is better)
- **RMSE** - Root Mean Square Error (lower is better)
- **MAE** - Mean Absolute Error (lower is better)

## 🎯 How to Use

### 1. Data Overview
- Upload your CSV file or use the default dataset
- Explore data distributions and correlations
- View statistical summaries

### 2. Model Training
- Click "Train Models" to build all three models
- Compare performance metrics
- Identify the best-performing model

### 3. Price Prediction
- Select your preferred model
- Input house features using the interactive form
- Get instant price predictions with insights

## 🌐 Deployment Options

### Streamlit Cloud (Free & Recommended)
1. Push code to GitHub
2. Visit [share.streamlit.io](https://share.streamlit.io)
3. Connect repository and deploy

### Other Platforms:
- **Heroku** - Full deployment guide included
- **Railway** - Simple GitHub integration
- **Google Cloud Platform** - Enterprise-scale deployment

## 🔧 Customization

### Adding New Features:
```python
# Add new categorical features to preprocessing
categorical_columns = ['mainroad', 'guestroom', 'your_new_feature']

# Add new models
models = {
    'Random Forest': RandomForestRegressor(),
    'Your New Model': YourModelClass()
}
```

### Styling:
Modify the CSS in the `st.markdown()` sections to customize colors, fonts, and layout.

## 📈 Performance Expectations

Based on the dataset characteristics:
- **Expected R² Score**: 0.75-0.90
- **Training Time**: 30-60 seconds
- **Prediction Time**: < 1 second

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📋 Requirements

- Python 3.8+
- 8GB RAM recommended
- Modern web browser
- Internet connection (for initial package installation)

## 🐛 Troubleshooting

### Common Issues:

**"Module not found" error:**
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**Port already in use:**
```bash
streamlit run app.py --server.port 8502
```

**CSV upload issues:**
- Ensure your CSV has the correct column names
- Check file encoding (should be UTF-8)

## 📞 Support

- **Streamlit Issues**: [Streamlit Community Forum](https://discuss.streamlit.io/)
- **ML Questions**: [Scikit-learn Documentation](https://scikit-learn.org/)
- **General Python**: [Python.org](https://www.python.org/)

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- Built with [Streamlit](https://streamlit.io/)
- Machine learning powered by [Scikit-learn](https://scikit-learn.org/)
- Visualizations created with [Plotly](https://plotly.com/)

---

**🚀 Ready to predict house prices? Run `streamlit run app.py` and start exploring!**