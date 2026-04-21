# 🚗 Car Price Prediction - Streamlit Deployment

This project predicts car prices using machine learning models (Linear Regression and Lasso Regression) deployed with Streamlit.

## 📋 Project Structure

```
car prize prediction/
├── app.py                              # Streamlit application
├── train_model.py                      # Script to train models
├── requirements.txt                    # Python dependencies
├── Project_8_Car_Price_Prediction.ipynb # Original Jupyter notebook
├── models/                             # Trained model files
│   ├── linear_regression_model.pkl
│   ├── lasso_model.pkl
│   └── feature_names.pkl
└── dataset/
    └── car data.csv                    # Training dataset
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the Models

```bash
python train_model.py
```

This will:
- Load the car dataset
- Encode categorical variables
- Train Linear Regression and Lasso models
- Save the trained models to the `models/` directory

### 3. Run the Streamlit App

```bash
streamlit run app.py
```

The app will open in your default browser at `http://localhost:8501`

## 🎯 Features

- **Interactive UI**: User-friendly interface to input car details
- **Multiple Models**: Compare predictions from Linear Regression and Lasso models
- **Real-time Predictions**: Get instant price predictions
- **Model Information**: View model details and features used

## 📊 Input Parameters

The application accepts the following car parameters:

- **Year**: Year of manufacture (1990-2024)
- **Fuel Type**: Petrol, Diesel, or CNG
- **Kilometers Driven**: Distance traveled
- **Seller Type**: Dealer or Individual
- **Transmission**: Manual or Automatic
- **Number of Owners**: 1-4
- **Mileage**: Fuel efficiency (km/l)
- **Engine**: Engine displacement (CC)
- **Power**: Engine power (bhp)

## 📈 Models Used

1. **Linear Regression**: A basic regression model that assumes a linear relationship between features and price
2. **Lasso Regression**: A regularized regression model that adds L1 penalty to prevent overfitting

## 🌐 Deployment Options

### Option 1: Local Deployment
Run the application locally using the commands above.

### Option 2: Streamlit Cloud (Free)
1. Push your project to GitHub
2. Visit [Streamlit Cloud](https://streamlit.io/cloud)
3. Click "New app" and connect your GitHub repository
4. Select the main branch and specify `app.py` as the entry point
5. Click "Deploy"

### Option 3: Heroku, AWS, or Other Cloud Platforms
Create a `Procfile`:
```
web: streamlit run app.py --logger.level=error
```

Set the port using:
```bash
streamlit run app.py --server.port=$PORT --server.headless true
```

## 📝 Model Training Details

- **Dataset**: Car price dataset with 301 entries
- **Train/Test Split**: 90% training, 10% testing
- **Features**: 10 features after encoding categorical variables
- **Categorical Encoding**:
  - Fuel Type: Petrol (0), Diesel (1), CNG (2)
  - Seller Type: Dealer (0), Individual (1)
  - Transmission: Manual (0), Automatic (1)

## 🔧 Troubleshooting

### Models not found error
- Ensure you've run `python train_model.py` first
- Verify that the `models/` directory exists and contains the pickle files

### CSV file not found
- Ensure `dataset/car data.csv` exists in the correct path
- Check the file path in `train_model.py`

### Port already in use
Run on a different port:
```bash
streamlit run app.py --server.port 8502
```

## 📚 Dependencies

- **streamlit**: Web app framework
- **pandas**: Data manipulation
- **scikit-learn**: Machine learning models
- **numpy**: Numerical computing

## 📄 License

This project is open source and available for educational purposes.

## 👨‍💻 Author

Created for car price prediction analysis and deployment demonstration.

---

**Enjoy your car price predictions!** 🚗✨
