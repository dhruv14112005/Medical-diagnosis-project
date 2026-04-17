"""
Medical Diagnosis System - Streamlit Web Application
----------------------------------------------------
A user-friendly web interface for diabetes risk prediction.

Features:
- Input patient medical parameters
- Real-time prediction with probability
- Visual feedback with color-coded results
- Information about each input parameter

Run the app:
    streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# Page configuration
st.set_page_config(
    page_title="Diabetes Risk Predictor",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1E88E5;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-box {
        padding: 2rem;
        border-radius: 10px;
        text-align: center;
        margin: 1rem 0;
    }
    .positive-result {
        background-color: #ffebee;
        border: 2px solid #e53935;
    }
    .negative-result {
        background-color: #e8f5e9;
        border: 2px solid #43a047;
    }
    .metric-card {
        background-color: #f5f5f5;
        padding: 1rem;
        border-radius: 8px;
        margin: 0.5rem 0;
    }
    .stButton>button {
        width: 100%;
        background-color: #1E88E5;
        color: white;
        font-size: 1.2rem;
        padding: 0.75rem;
        border-radius: 8px;
    }
    .stButton>button:hover {
        background-color: #1565C0;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model_and_scaler():
    """
    Load the trained model and scaler from disk.
    Uses Streamlit's caching to avoid reloading on every interaction.
    """
    model_path = 'models/best_model.pkl'
    scaler_path = 'models/scaler.pkl'
    features_path = 'models/feature_names.pkl'
    
    # Check if model files exist
    if not os.path.exists(model_path):
        st.error("⚠️ Model not found! Please run `python main.py` first to train the model.")
        st.stop()
    
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path) if os.path.exists(scaler_path) else None
    features = joblib.load(features_path) if os.path.exists(features_path) else None
    
    return model, scaler, features


def get_feature_info():
    """
    Return information about each feature for user guidance.
    """
    return {
        'Pregnancies': {
            'description': 'Number of times pregnant',
            'min': 0,
            'max': 17,
            'default': 1,
            'help': 'Enter the number of pregnancies (0 for males or if not applicable)'
        },
        'Glucose': {
            'description': 'Plasma glucose concentration (mg/dL)',
            'min': 0,
            'max': 200,
            'default': 100,
            'help': 'Blood glucose level after 2 hours in an oral glucose tolerance test. Normal: 70-100, Pre-diabetic: 100-125, Diabetic: >125'
        },
        'BloodPressure': {
            'description': 'Diastolic blood pressure (mm Hg)',
            'min': 0,
            'max': 122,
            'default': 70,
            'help': 'Diastolic blood pressure. Normal: 60-80, Elevated: 80-90, High: >90'
        },
        'SkinThickness': {
            'description': 'Triceps skin fold thickness (mm)',
            'min': 0,
            'max': 99,
            'default': 20,
            'help': 'Triceps skin fold thickness, used to estimate body fat percentage'
        },
        'Insulin': {
            'description': '2-Hour serum insulin (mu U/ml)',
            'min': 0,
            'max': 846,
            'default': 80,
            'help': 'Serum insulin level 2 hours after glucose intake. Normal fasting: 2-25'
        },
        'BMI': {
            'description': 'Body Mass Index (kg/m²)',
            'min': 0.0,
            'max': 67.1,
            'default': 25.0,
            'help': 'Weight in kg divided by height in meters squared. Underweight: <18.5, Normal: 18.5-24.9, Overweight: 25-29.9, Obese: >30'
        },
        'DiabetesPedigreeFunction': {
            'description': 'Diabetes pedigree function',
            'min': 0.078,
            'max': 2.42,
            'default': 0.5,
            'help': 'A function that scores likelihood of diabetes based on family history. Higher values indicate stronger genetic influence.'
        },
        'Age': {
            'description': 'Age in years',
            'min': 21,
            'max': 81,
            'default': 30,
            'help': 'Patient age. Diabetes risk generally increases with age, especially after 45.'
        }
    }


def main():
    """
    Main function to render the Streamlit application.
    """
    # Load model
    model, scaler, feature_names = load_model_and_scaler()
    feature_info = get_feature_info()
    
    # Header
    st.markdown('<h1 class="main-header">🏥 Diabetes Risk Prediction System</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Enter patient medical parameters to assess diabetes risk</p>', unsafe_allow_html=True)
    
    # Sidebar with information
    with st.sidebar:
        st.image("[img.icons8.com](https://img.icons8.com/color/96/000000/heart-health.png)", width=100)
        st.title("About")
        st.markdown("""
        This application uses Machine Learning to predict the risk of diabetes based on 
        medical parameters.
        
        **How to use:**
        1. Enter the patient's medical data
        2. Click 'Predict Risk'
        3. View the prediction result
        
        **Note:** This is for educational purposes only and should not replace professional 
        medical diagnosis.
        """)
        
        st.markdown("---")
        st.markdown("### Model Information")
        st.write(f"**Model Type:** {type(model).__name__}")
        
        st.markdown("---")
        st.markdown("### Dataset")
        st.write("Pima Indians Diabetes Dataset")
        st.write("768 samples, 8 features")
    
    # Main content - Input form
    st.markdown("### 📋 Patient Information")
    
    # Create two columns for inputs
    col1, col2 = st.columns(2)
    
    input_data = {}
    
    with col1:
        st.markdown("#### Basic Information")
        
        input_data['Age'] = st.slider(
            "Age",
            min_value=feature_info['Age']['min'],
            max_value=feature_info['Age']['max'],
            value=feature_info['Age']['default'],
            help=feature_info['Age']['help']
        )
        
        input_data['Pregnancies'] = st.number_input(
            "Number of Pregnancies",
            min_value=feature_info['Pregnancies']['min'],
            max_value=feature_info['Pregnancies']['max'],
            value=feature_info['Pregnancies']['default'],
            help=feature_info['Pregnancies']['help']
        )
        
        input_data['BMI'] = st.slider(
            "BMI (Body Mass Index)",
            min_value=feature_info['BMI']['min'],
            max_value=feature_info['BMI']['max'],
            value=feature_info['BMI']['default'],
            step=0.1,
            help=feature_info['BMI']['help']
        )
        
        input_data['DiabetesPedigreeFunction'] = st.slider(
            "Diabetes Pedigree Function",
            min_value=feature_info['DiabetesPedigreeFunction']['min'],
            max_value=feature_info['DiabetesPedigreeFunction']['max'],
            value=feature_info['DiabetesPedigreeFunction']['default'],
            step=0.01,
            help=feature_info['DiabetesPedigreeFunction']['help']
        )
    
    with col2:
        st.markdown("#### Medical Measurements")
        
        input_data['Glucose'] = st.slider(
            "Glucose Level (mg/dL)",
            min_value=feature_info['Glucose']['min'],
            max_value=feature_info['Glucose']['max'],
            value=feature_info['Glucose']['default'],
            help=feature_info['Glucose']['help']
        )
        
        input_data['BloodPressure'] = st.slider(
            "Blood Pressure (mm Hg)",
            min_value=feature_info['BloodPressure']['min'],
            max_value=feature_info['BloodPressure']['max'],
            value=feature_info['BloodPressure']['default'],
            help=feature_info['BloodPressure']['help']
        )
        
        input_data['Insulin'] = st.slider(
            "Insulin Level (mu U/ml)",
            min_value=feature_info['Insulin']['min'],
            max_value=feature_info['Insulin']['max'],
            value=feature_info['Insulin']['default'],
            help=feature_info['Insulin']['help']
        )
        
        input_data['SkinThickness'] = st.slider(
            "Skin Thickness (mm)",
            min_value=feature_info['SkinThickness']['min'],
            max_value=feature_info['SkinThickness']['max'],
            value=feature_info['SkinThickness']['default'],
            help=feature_info['SkinThickness']['help']
        )
    
    st.markdown("---")
    
    # Prediction button
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        predict_button = st.button("🔍 Predict Diabetes Risk", use_container_width=True)
    
    if predict_button:
        # Prepare input data
        if feature_names:
            input_df = pd.DataFrame([input_data])[feature_names]
        else:
            input_df = pd.DataFrame([input_data])
        
        # Scale if scaler exists
        if scaler is not None:
            input_scaled = scaler.transform(input_df)
        else:
            input_scaled = input_df.values
        
        # Make prediction
        prediction = model.predict(input_scaled)[0]
        
        # Get probability if available
        if hasattr(model, 'predict_proba'):
            probability = model.predict_proba(input_scaled)[0]
            prob_positive = probability[1] * 100
            prob_negative = probability[0] * 100
        else:
            prob_positive = 100 if prediction == 1 else 0
            prob_negative = 100 - prob_positive
        
        # Display results
        st.markdown("---")
        st.markdown("### 📊 Prediction Results")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if prediction == 1:
                st.error("⚠️ **HIGH RISK** of Diabetes")
                st.markdown(f"""
                <div class="prediction-box positive-result">
                    <h2 style="color: #e53935;">Positive for Diabetes Risk</h2>
                    <h3>Probability: {prob_positive:.1f}%</h3>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.success("✅ **LOW RISK** of Diabetes")
                st.markdown(f"""
                <div class="prediction-box negative-result">
                    <h2 style="color: #43a047;">Negative for Diabetes Risk</h2>
                    <h3>Probability: {prob_negative:.1f}%</h3>
                </div>
                """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("#### Risk Probability Breakdown")
            
            # Progress bars for probabilities
            st.write("**No Diabetes Risk:**")
            st.progress(prob_negative / 100)
            st.write(f"{prob_negative:.1f}%")
            
            st.write("**Diabetes Risk:**")
            st.progress(prob_positive / 100)
            st.write(f"{prob_positive:.1f}%")
        
        # Input summary
        st.markdown("---")
        st.markdown("### 📝 Input Summary")
        
        input_df_display = pd.DataFrame({
            'Parameter': list(input_data.keys()),
            'Value': list(input_data.values()),
            'Description': [feature_info[k]['description'] for k in input_data.keys()]
        })
        
        st.dataframe(input_df_display, use_container_width=True, hide_index=True)
        
        # Recommendations
        st.markdown("---")
        st.markdown("### 💡 Recommendations")
        
        if prediction == 1:
            st.warning("""
            Based on the analysis, you may have elevated diabetes risk. Consider:
            
            1. **Consult a Healthcare Professional** - Schedule an appointment for proper diagnosis
            2. **Regular Monitoring** - Check blood glucose levels regularly
            3. **Lifestyle Modifications** - Consider dietary changes and regular exercise
            4. **Family History Review** - Discuss genetic factors with your doctor
            
            ⚠️ **Disclaimer:** This is an AI-based prediction tool for educational purposes. 
            Please consult a qualified healthcare professional for accurate diagnosis and treatment.
            """)
        else:
            st.info("""
            Your current parameters indicate lower diabetes risk. To maintain good health:
            
            1. **Maintain Healthy Weight** - Keep BMI in normal range (18.5-24.9)
            2. **Regular Exercise** - At least 150 minutes of moderate activity per week
            3. **Balanced Diet** - Focus on whole grains, vegetables, and lean proteins
            4. **Regular Check-ups** - Annual health screenings are recommended
            
            ℹ️ **Note:** Low risk doesn't mean no risk. Continue healthy habits!
            """)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666; font-size: 0.9rem;">
        <p>Medical Diagnosis System - Machine Learning Project</p>
        <p>Built with Streamlit, Scikit-learn, and Python</p>
        <p>⚠️ For Educational Purposes Only - Not a Substitute for Professional Medical Advice</p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
