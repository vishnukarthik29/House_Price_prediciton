import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import joblib
import io

# Set page config
st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-container {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Title
st.markdown('<h1 class="main-header">🏠 House Price Prediction App</h1>', unsafe_allow_html=True)

# Initialize session state
if 'model_trained' not in st.session_state:
    st.session_state.model_trained = False
if 'models' not in st.session_state:
    st.session_state.models = {}
if 'scalers' not in st.session_state:
    st.session_state.scalers = {}
if 'encoders' not in st.session_state:
    st.session_state.encoders = {}
if 'feature_columns' not in st.session_state:
    st.session_state.feature_columns = []

@st.cache_data
def load_data():
    """Load the housing dataset"""
    try:
        # Try to load from uploaded file first
        data = pd.read_csv('Housing.csv')
        return data
    except:
        # If file not found, create sample data structure
        st.error("Housing.csv not found. Please upload your dataset.")
        return None

def preprocess_data(data):
    """Preprocess the data for machine learning"""
    # Create a copy
    df = data.copy()
    
    # Initialize encoders
    encoders = {}
    categorical_columns = ['mainroad', 'guestroom', 'basement', 'hotwaterheating', 
                          'airconditioning', 'prefarea', 'furnishingstatus']
    
    # Encode categorical variables
    for col in categorical_columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        encoders[col] = le
    
    # Separate features and target
    X = df.drop('price', axis=1)
    y = df['price']
    
    # Scale numerical features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled = pd.DataFrame(X_scaled, columns=X.columns)
    
    return X_scaled, y, encoders, scaler

def train_models(X, y):
    """Train multiple machine learning models"""
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Define models
    models = {
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
        'Gradient Boosting': GradientBoostingRegressor(random_state=42),
        'Linear Regression': LinearRegression()
    }
    
    # Train models and store results
    model_results = {}
    trained_models = {}
    
    for name, model in models.items():
        # Train model
        model.fit(X_train, y_train)
        
        # Make predictions
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        model_results[name] = {
            'MSE': mse,
            'RMSE': rmse,
            'MAE': mae,
            'R2': r2,
            'predictions': y_pred,
            'actual': y_test
        }
        
        trained_models[name] = model
    
    return trained_models, model_results, X_test, y_test

def create_model_comparison_chart(results):
    """Create a comparison chart for model performance"""
    models = list(results.keys())
    r2_scores = [results[model]['R2'] for model in models]
    rmse_scores = [results[model]['RMSE'] for model in models]
    
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=('R² Score (Higher is Better)', 'RMSE (Lower is Better)'),
        specs=[[{"secondary_y": False}, {"secondary_y": False}]]
    )
    
    # R2 Score
    fig.add_trace(
        go.Bar(x=models, y=r2_scores, name='R² Score', marker_color='lightblue'),
        row=1, col=1
    )
    
    # RMSE
    fig.add_trace(
        go.Bar(x=models, y=rmse_scores, name='RMSE', marker_color='lightcoral'),
        row=1, col=2
    )
    
    fig.update_layout(height=400, showlegend=False)
    return fig

def create_prediction_scatter(actual, predicted, model_name):
    """Create scatter plot of actual vs predicted values"""
    fig = px.scatter(
        x=actual, y=predicted,
        labels={'x': 'Actual Price', 'y': 'Predicted Price'},
        title=f'Actual vs Predicted Prices - {model_name}'
    )
    
    # Add perfect prediction line
    min_val = min(min(actual), min(predicted))
    max_val = max(max(actual), max(predicted))
    fig.add_trace(
        go.Scatter(x=[min_val, max_val], y=[min_val, max_val], 
                  mode='lines', name='Perfect Prediction', 
                  line=dict(dash='dash', color='red'))
    )
    
    return fig

# Sidebar
st.sidebar.header("Navigation")
page = st.sidebar.selectbox("Choose a page", ["Data Overview", "Model Training", "Price Prediction"])

# File upload
uploaded_file = st.sidebar.file_uploader("Upload Housing Dataset (CSV)", type="csv")

# Load data
if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)
else:
    data = load_data()

if data is not None:
    if page == "Data Overview":
        st.header("📊 Data Overview")
        
        # Dataset info
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Records", len(data))
        with col2:
            st.metric("Features", len(data.columns) - 1)
        with col3:
            st.metric("Target Variable", "Price")
        
        # Display data
        st.subheader("Dataset Sample")
        st.dataframe(data.head(10))
        
        # Data statistics
        st.subheader("Statistical Summary")
        st.dataframe(data.describe())
        
        # Visualizations
        st.subheader("Data Visualizations")
        
        # Price distribution
        fig_hist = px.histogram(data, x='price', title='Price Distribution', nbins=30)
        st.plotly_chart(fig_hist, use_container_width=True)
        
        # Correlation heatmap for numerical features
        numerical_cols = ['price', 'area', 'bedrooms', 'bathrooms', 'stories', 'parking']
        corr_matrix = data[numerical_cols].corr()
        
        fig_heatmap = px.imshow(corr_matrix, 
                               title='Correlation Heatmap',
                               labels=dict(color="Correlation"),
                               color_continuous_scale='RdBu')
        st.plotly_chart(fig_heatmap, use_container_width=True)
        
        # Feature distributions
        col1, col2 = st.columns(2)
        with col1:
            fig_area = px.scatter(data, x='area', y='price', title='Price vs Area')
            st.plotly_chart(fig_area, use_container_width=True)
        
        with col2:
            fig_bedrooms = px.box(data, x='bedrooms', y='price', title='Price vs Bedrooms')
            st.plotly_chart(fig_bedrooms, use_container_width=True)

    elif page == "Model Training":
        st.header("🤖 Model Training")
        
        if st.button("Train Models", type="primary"):
            with st.spinner("Training machine learning models..."):
                # Preprocess data
                X, y, encoders, scaler = preprocess_data(data)
                
                # Train models
                models, results, X_test, y_test = train_models(X, y)
                
                # Store in session state
                st.session_state.models = models
                st.session_state.model_results = results
                st.session_state.encoders = encoders
                st.session_state.scaler = scaler
                st.session_state.feature_columns = X.columns.tolist()
                st.session_state.model_trained = True
                
                st.success("Models trained successfully!")
        
        if st.session_state.model_trained:
            st.subheader("Model Performance Comparison")
            
            # Display metrics table
            results_df = pd.DataFrame({
                'Model': list(st.session_state.model_results.keys()),
                'R² Score': [f"{results['R2']:.4f}" for results in st.session_state.model_results.values()],
                'RMSE': [f"{results['RMSE']:,.0f}" for results in st.session_state.model_results.values()],
                'MAE': [f"{results['MAE']:,.0f}" for results in st.session_state.model_results.values()]
            })
            
            st.dataframe(results_df, use_container_width=True)
            
            # Model comparison chart
            fig_comparison = create_model_comparison_chart(st.session_state.model_results)
            st.plotly_chart(fig_comparison, use_container_width=True)
            
            # Best model
            best_model = max(st.session_state.model_results.keys(), 
                           key=lambda x: st.session_state.model_results[x]['R2'])
            st.success(f"🏆 Best Model: {best_model} (R² = {st.session_state.model_results[best_model]['R2']:.4f})")
            
            # Prediction scatter plot for best model
            st.subheader(f"Prediction Accuracy - {best_model}")
            results = st.session_state.model_results[best_model]
            fig_scatter = create_prediction_scatter(results['actual'], results['predictions'], best_model)
            st.plotly_chart(fig_scatter, use_container_width=True)

    elif page == "Price Prediction":
        st.header("🏡 House Price Prediction")
        
        if not st.session_state.model_trained:
            st.warning("Please train the models first in the 'Model Training' section.")
        else:
            # Model selection
            selected_model = st.selectbox("Select Model", list(st.session_state.models.keys()))
            
            st.subheader("Enter House Features")
            
            # Create input form
            col1, col2, col3 = st.columns(3)
            
            with col1:
                area = st.number_input("Area (sq ft)", min_value=1000, max_value=15000, value=5000)
                bedrooms = st.selectbox("Bedrooms", [1, 2, 3, 4, 5, 6], index=2)
                bathrooms = st.selectbox("Bathrooms", [1, 2, 3, 4], index=1)
                stories = st.selectbox("Stories", [1, 2, 3, 4], index=1)
            
            with col2:
                parking = st.selectbox("Parking Spaces", [0, 1, 2, 3], index=1)
                mainroad = st.selectbox("Main Road Access", ["yes", "no"])
                guestroom = st.selectbox("Guest Room", ["yes", "no"], index=1)
                basement = st.selectbox("Basement", ["yes", "no"], index=1)
            
            with col3:
                hotwaterheating = st.selectbox("Hot Water Heating", ["yes", "no"], index=1)
                airconditioning = st.selectbox("Air Conditioning", ["yes", "no"])
                prefarea = st.selectbox("Preferred Area", ["yes", "no"])
                furnishingstatus = st.selectbox("Furnishing Status", 
                                              ["furnished", "semi-furnished", "unfurnished"])
            
            if st.button("Predict Price", type="primary"):
                # Prepare input data
                input_data = pd.DataFrame({
                    'area': [area],
                    'bedrooms': [bedrooms],
                    'bathrooms': [bathrooms],
                    'stories': [stories],
                    'mainroad': [mainroad],
                    'guestroom': [guestroom],
                    'basement': [basement],
                    'hotwaterheating': [hotwaterheating],
                    'airconditioning': [airconditioning],
                    'parking': [parking],
                    'prefarea': [prefarea],
                    'furnishingstatus': [furnishingstatus]
                })
                
                # Encode categorical variables
                categorical_columns = ['mainroad', 'guestroom', 'basement', 'hotwaterheating', 
                                     'airconditioning', 'prefarea', 'furnishingstatus']
                
                for col in categorical_columns:
                    input_data[col] = st.session_state.encoders[col].transform(input_data[col])
                
                # Scale the data
                input_scaled = st.session_state.scaler.transform(input_data)
                
                # Make prediction
                model = st.session_state.models[selected_model]
                prediction = model.predict(input_scaled)[0]
                
                # Display prediction
                st.success(f"🏠 Predicted House Price: ₹{prediction:,.0f}")
                
                # Additional insights
                st.subheader("Prediction Insights")
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Price per Sq Ft", f"₹{prediction/area:.0f}")
                with col2:
                    model_r2 = st.session_state.model_results[selected_model]['R2']
                    st.metric("Model Accuracy (R²)", f"{model_r2:.3f}")
                with col3:
                    model_rmse = st.session_state.model_results[selected_model]['RMSE']
                    st.metric("Model RMSE", f"₹{model_rmse:,.0f}")

    # Download section in sidebar
    if st.session_state.model_trained:
        st.sidebar.header("📥 Download Models")
        
        # Create download buttons for models
        for model_name, model in st.session_state.models.items():
            model_buffer = io.BytesIO()
            joblib.dump(model, model_buffer)
            model_buffer.seek(0)
            
            st.sidebar.download_button(
                label=f"Download {model_name}",
                data=model_buffer,
                file_name=f"{model_name.lower().replace(' ', '_')}_model.joblib",
                mime="application/octet-stream"
            )

else:
    st.error("Please upload a housing dataset to continue.")
    st.info("Your CSV should contain columns: price, area, bedrooms, bathrooms, stories, mainroad, guestroom, basement, hotwaterheating, airconditioning, parking, prefarea, furnishingstatus")

# Footer
st.markdown("---")
st.markdown("🏠 **House Price Prediction App** - Built with Streamlit and Scikit-learn")