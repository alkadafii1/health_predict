"""
HEALTH RISK PREDICTION APP - Streamlit Application
Jalankan: streamlit run app.py
"""
import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
import plotly.graph_objects as go

# ==================== PAGE CONFIG ====================
st.set_page_config(
    page_title="Health Risk Predictor",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================== CUSTOM CSS ====================
st.markdown("""
<style>
    .main-title {
        font-size: 2.8rem;
        color: #1E3A8A;
        text-align: center;
        padding: 1rem;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 1rem;
    }
    .stButton>button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        font-weight: bold;
        border: none;
        padding: 1rem 2rem;
        border-radius: 10px;
        width: 100%;
        font-size: 1.1rem;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(102, 126, 234, 0.4);
    }
    .result-box {
        padding: 2rem;
        border-radius: 15px;
        margin: 1.5rem 0;
        text-align: center;
        box-shadow: 0 8px 16px rgba(0,0,0,0.1);
    }
    .low-risk {
        background: linear-gradient(135deg, #D1FAE5 0%, #A7F3D0 100%);
        border: 3px solid #10B981;
        color: #065F46;
    }
    .high-risk {
        background: linear-gradient(135deg, #FEE2E2 0%, #FECACA 100%);
        border: 3px solid #EF4444;
        color: #7F1D1D;
    }
    .metric-card {
        background-color: white;
        border-radius: 12px;
        padding: 1.2rem;
        box-shadow: 0 4px 12px rgba(0,0,0,0.08);
        text-align: center;
        border-top: 4px solid #3B82F6;
        height: 160px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
    }
</style>
""", unsafe_allow_html=True)

# ==================== LOAD MODEL ====================
@st.cache_resource
def load_model():
    """Load trained model and artifacts"""
    try:
        # Cek apakah model sudah ada
        if not os.path.exists('models/model.pkl'):
            st.error("⚠️ Model belum ditraining!")
            st.info("""
            **Langkah-langkah:**
            1. Pastikan file `HealthLifestyleDataset.csv` ada di folder ini
            2. Jalankan `train_model.py` untuk training model
            3. Setelah training selesai, refresh halaman ini
            
            **Cara menjalankan training:**
            ```bash
            python train_model.py
            ```
            """)
            return None, None, None
        
        # Load model
        with open('models/model.pkl', 'rb') as f:
            model = pickle.load(f)
        
        # Load scaler
        with open('models/scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        
        # Load feature names
        with open('models/feature_names.pkl', 'rb') as f:
            feature_names = pickle.load(f)
        
        return model, scaler, feature_names
        
    except Exception as e:
        st.error(f"❌ Error loading model: {str(e)}")
        return None, None, None

# ==================== CALCULATION FUNCTIONS ====================
def calculate_bmi(weight_kg, height_cm):
    """Calculate BMI from weight and height"""
    height_m = height_cm / 100
    return weight_kg / (height_m ** 2)

def get_bmi_category(bmi):
    """Get BMI category"""
    if bmi < 18.5:
        return "Underweight", "#3B82F6"
    elif bmi < 25:
        return "Normal", "#10B981"
    elif bmi < 30:
        return "Overweight", "#F59E0B"
    else:
        return "Obese", "#EF4444"

def get_blood_pressure_category(systolic, diastolic):
    """Get blood pressure category"""
    if systolic < 120 and diastolic < 80:
        return "Normal", "#10B981"
    elif systolic < 130 and diastolic < 80:
        return "Elevated", "#F59E0B"
    elif systolic < 140 or diastolic < 90:
        return "Hypertension Stage 1", "#F97316"
    else:
        return "Hypertension Stage 2", "#EF4444"

# ==================== INPUT FORM ====================
def create_input_form():
    """Create user input form"""
    st.markdown('<h1 class="main-title">🏥 Health Risk Predictor</h1>', unsafe_allow_html=True)
    st.markdown("""
    <div style='text-align: center; color: #4B5563; margin-bottom: 2rem;'>
    Predict your health risk based on lifestyle and health factors.<br>
    <small>Fill in your information below to get a personalized risk assessment.</small>
    </div>
    """, unsafe_allow_html=True)
    
    # PERSONAL INFORMATION
    st.markdown("## 📋 Personal Information")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        age = st.slider("**Age**", 18, 100, 30, 
                       help="Your age in years")
        gender = st.radio("**Gender**", ["Male", "Female"])
    
    with col2:
        weight = st.slider("**Weight (kg)**", 40, 150, 70,
                          help="Your weight in kilograms")
        height = st.slider("**Height (cm)**", 140, 220, 170,
                          help="Your height in centimeters")
        
        # Calculate and display BMI
        bmi = calculate_bmi(weight, height)
        bmi_category, bmi_color = get_bmi_category(bmi)
        
        st.markdown(f"""
        <div style='background-color: {bmi_color}20; padding: 0.5rem; border-radius: 8px; text-align: center; margin-top: 0.5rem;'>
            <div style='font-size: 0.9rem; color: #6B7280;'>Your BMI</div>
            <div style='font-size: 1.2rem; font-weight: bold; color: {bmi_color};'>{bmi:.1f} ({bmi_category})</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        family_history = st.radio("**Family History**", 
                                 ["No", "Yes"],
                                 help="Family history of serious diseases?")
        smoker = st.radio("**Smoking**", ["No", "Yes"])
        alcohol = st.radio("**Alcohol Consumption**", ["No", "Yes"])
    
    # LIFESTYLE FACTORS
    st.markdown("## 🏃‍♂️ Lifestyle Factors")
    
    col4, col5 = st.columns(2)
    
    with col4:
        daily_steps = st.select_slider(
            "**Daily Activity Level**",
            options=["Sedentary (<5k steps)", "Light (5-8k steps)", 
                    "Moderate (8-12k steps)", "Active (>12k steps)"],
            value="Moderate (8-12k steps)"
        )
        
        # Map to actual steps
        steps_map = {
            "Sedentary (<5k steps)": 4000,
            "Light (5-8k steps)": 6500,
            "Moderate (8-12k steps)": 10000,
            "Active (>12k steps)": 15000
        }
        steps_value = steps_map[daily_steps]
        
        sleep_hours = st.slider("**Sleep Hours per Day**", 3.0, 12.0, 7.0, 0.5,
                               help="Hours of sleep per night")
    
    with col5:
        water_intake = st.select_slider(
            "**Water Intake**",
            options=["Very Low (<1L)", "Low (1-2L)", "Adequate (2-3L)", "Good (>3L)"],
            value="Adequate (2-3L)"
        )
        
        # Map to liters
        water_map = {
            "Very Low (<1L)": 0.8,
            "Low (1-2L)": 1.5,
            "Adequate (2-3L)": 2.5,
            "Good (>3L)": 3.5
        }
        water_value = water_map[water_intake]
        
        calories = st.slider("**Daily Calories**", 1000, 5000, 2200,
                            help="Estimated daily calorie intake")
    
    # HEALTH METRICS
    st.markdown("## ❤️ Health Metrics")
    
    col6, col7 = st.columns(2)
    
    with col6:
        systolic = st.slider("**Systolic BP**", 90, 200, 120,
                            help="Systolic blood pressure (upper number)")
        diastolic = st.slider("**Diastolic BP**", 60, 130, 80,
                             help="Diastolic blood pressure (lower number)")
        
        # Blood pressure category
        bp_category, bp_color = get_blood_pressure_category(systolic, diastolic)
        
        st.markdown(f"""
        <div style='background-color: {bp_color}20; padding: 0.5rem; border-radius: 8px; text-align: center; margin-top: 0.5rem;'>
            <div style='font-size: 0.9rem; color: #6B7280;'>Blood Pressure</div>
            <div style='font-size: 1.1rem; font-weight: bold; color: {bp_color};'>{bp_category}</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col7:
        resting_hr = st.slider("**Resting Heart Rate**", 50, 120, 75,
                              help="Heart rate at rest (bpm)")
        
        cholesterol = st.select_slider(
            "**Cholesterol Level**",
            options=["Normal (<200)", "Borderline (200-240)", "High (>240)"],
            value="Normal (<200)"
        )
        
        # Map to numeric value
        chol_map = {
            "Normal (<200)": 180,
            "Borderline (200-240)": 220,
            "High (>240)": 260
        }
        chol_value = chol_map[cholesterol]
    
    # Prediction button
    st.markdown("<br>", unsafe_allow_html=True)
    predict_button = st.button("🔍 ANALYZE MY HEALTH RISK", 
                             type="primary", 
                             use_container_width=True,
                             help="Click to analyze your health risk")
    
    # Return all input values
    input_data = {
        'age': age,
        'gender': 1 if gender == "Male" else 0,
        'bmi': bmi,
        'daily_steps': steps_value,
        'sleep_hours': sleep_hours,
        'water_intake': water_value,
        'calories': calories,
        'smoker': 1 if smoker == "Yes" else 0,
        'alcohol': 1 if alcohol == "Yes" else 0,
        'resting_hr': resting_hr,
        'systolic_bp': systolic,
        'diastolic_bp': diastolic,
        'cholesterol': chol_value,
        'family_history': 1 if family_history == "Yes" else 0
    }
    
    return input_data, predict_button

# ==================== DISPLAY RESULTS ====================
def display_results(prediction, probability, input_data, model_info):
    """Display prediction results"""
    
    # Determine risk level
    if prediction == 1:
        risk_color = "#EF4444"
        risk_bg = "high-risk"
        risk_text = "HIGH RISK DETECTED"
        icon = "⚠️"
        message = "Based on your inputs, the model predicts a high risk of health issues."
        advice = "We recommend consulting with a healthcare professional for a comprehensive checkup."
    else:
        risk_color = "#10B981"
        risk_bg = "low-risk"
        risk_text = "LOW RISK"
        icon = "✅"
        message = "Your lifestyle and health indicators suggest a low risk profile."
        advice = "Continue maintaining your healthy habits!"
    
    # Results header
    st.markdown(f"""
    <div class='result-box {risk_bg}'>
        <div style='font-size: 3rem; margin-bottom: 1rem;'>{icon}</div>
        <h2 style='color: {risk_color}; margin: 0 0 0.5rem 0;'>{risk_text}</h2>
        <p style='font-size: 1.1rem; margin: 0.5rem 0;'>{message}</p>
        <div style='font-size: 3rem; font-weight: bold; color: {risk_color}; margin: 1rem 0;'>
            {probability[1]*100:.1f}%<span style='font-size: 1.5rem;'> risk probability</span>
        </div>
        <p style='font-style: italic;'>{advice}</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Risk visualization
    st.markdown("### 📊 Risk Visualization")
    
    col_viz1, col_viz2 = st.columns([2, 1])
    
    with col_viz1:
        # Gauge chart
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=probability[1]*100,
            title={'text': "Health Risk Level"},
            domain={'x': [0, 1], 'y': [0, 1]},
            gauge={
                'axis': {'range': [0, 100], 'tickwidth': 1},
                'bar': {'color': risk_color, 'thickness': 0.75},
                'steps': [
                    {'range': [0, 30], 'color': "#10B981"},
                    {'range': [30, 70], 'color': "#F59E0B"},
                    {'range': [70, 100], 'color': "#EF4444"}
                ],
                'threshold': {
                    'line': {'color': "black", 'width': 4},
                    'thickness': 0.75,
                    'value': probability[1]*100
                }
            }
        ))
        
        fig_gauge.update_layout(height=300)
        st.plotly_chart(fig_gauge, use_container_width=True)
    
    with col_viz2:
        # Donut chart
        fig_donut = go.Figure(data=[go.Pie(
            labels=['Low Risk', 'High Risk'],
            values=[probability[0]*100, probability[1]*100],
            hole=0.7,
            marker_colors=['#10B981', risk_color],
            textinfo='none'
        )])
        
        fig_donut.update_layout(
            title="Risk Distribution",
            height=300,
            showlegend=True,
            annotations=[{
                'text': f'{probability[1]*100:.1f}%',
                'x': 0.5, 'y': 0.5,
                'font_size': 24,
                'showarrow': False,
                'font_color': risk_color
            }]
        )
        
        st.plotly_chart(fig_donut, use_container_width=True)
    
    # Health metrics dashboard
    st.markdown("### 📈 Your Health Metrics")
    
    col_metrics1, col_metrics2, col_metrics3, col_metrics4 = st.columns(4)
    
    metrics = [
        {
            'title': 'BMI',
            'value': f"{input_data['bmi']:.1f}",
            'category': get_bmi_category(input_data['bmi'])[0],
            'color': get_bmi_category(input_data['bmi'])[1],
            'icon': '⚖️'
        },
        {
            'title': 'Activity',
            'value': f"{input_data['daily_steps']:,}",
            'category': 'Active' if input_data['daily_steps'] >= 8000 else 'Inactive',
            'color': '#10B981' if input_data['daily_steps'] >= 8000 else '#EF4444',
            'icon': '🚶‍♂️'
        },
        {
            'title': 'Blood Pressure',
            'value': f"{input_data['systolic_bp']}/{input_data['diastolic_bp']}",
            'category': get_blood_pressure_category(input_data['systolic_bp'], input_data['diastolic_bp'])[0],
            'color': get_blood_pressure_category(input_data['systolic_bp'], input_data['diastolic_bp'])[1],
            'icon': '❤️'
        },
        {
            'title': 'Cholesterol',
            'value': f"{input_data['cholesterol']}",
            'category': 'Normal' if input_data['cholesterol'] < 200 else 'High',
            'color': '#10B981' if input_data['cholesterol'] < 200 else '#EF4444',
            'icon': '🩸'
        }
    ]
    
    for idx, metric in enumerate(metrics):
        col = [col_metrics1, col_metrics2, col_metrics3, col_metrics4][idx]
        with col:
            st.markdown(f"""
            <div class='metric-card'>
                <div style='font-size: 1.5rem; margin-bottom: 0.5rem;'>{metric['icon']}</div>
                <h4 style='color: #4B5563; margin: 0 0 0.5rem 0; font-size: 0.9rem;'>{metric['title']}</h4>
                <h2 style='color: #1F2937; margin: 0 0 0.5rem 0; font-size: 1.3rem;'>{metric['value']}</h2>
                <div style='background-color: {metric["color"]}20; color: {metric["color"]}; 
                           padding: 0.3rem 0.6rem; border-radius: 15px; font-weight: bold; 
                           font-size: 0.8rem; display: inline-block; margin: 0 auto;'>
                    {metric['category']}
                </div>
            </div>
            """, unsafe_allow_html=True)
    
    # Recommendations
    st.markdown("### 💡 Personalized Recommendations")
    
    recommendations = []
    
    # BMI recommendations
    bmi_cat, _ = get_bmi_category(input_data['bmi'])
    if bmi_cat in ["Overweight", "Obese"]:
        recommendations.append("**Weight Management:** Consider a balanced diet and regular exercise to achieve a healthy weight.")
    elif bmi_cat == "Underweight":
        recommendations.append("**Nutrition:** Increase calorie intake with nutrient-dense foods to reach a healthy weight.")
    
    # Activity recommendations
    if input_data['daily_steps'] < 8000:
        recommendations.append("**Physical Activity:** Aim for at least 8,000 steps daily. Start with short walks and gradually increase.")
    
    # Blood pressure recommendations
    bp_cat, _ = get_blood_pressure_category(input_data['systolic_bp'], input_data['diastolic_bp'])
    if bp_cat != "Normal":
        recommendations.append("**Blood Pressure:** Monitor your BP regularly. Reduce sodium intake and manage stress.")
    
    # Smoking/alcohol recommendations
    if input_data['smoker'] == 1:
        recommendations.append("**Smoking Cessation:** Consider quitting smoking. It's the single best thing you can do for your health.")
    if input_data['alcohol'] == 1:
        recommendations.append("**Alcohol Moderation:** Limit alcohol consumption to recommended levels.")
    
    # General recommendations
    recommendations.append("**Hydration:** Drink at least 2 liters of water daily.")
    recommendations.append("**Sleep:** Aim for 7-9 hours of quality sleep each night.")
    recommendations.append("**Regular Checkups:** Schedule annual health checkups with your doctor.")
    
    # Display recommendations in columns
    rec_col1, rec_col2 = st.columns(2)
    
    half = len(recommendations) // 2
    with rec_col1:
        for rec in recommendations[:half]:
            st.info(rec)
    
    with rec_col2:
        for rec in recommendations[half:]:
            st.info(rec)
    
    # Disclaimer
    st.markdown("---")
    st.warning("""
    **⚠️ Important Disclaimer:** 
    This prediction is based on machine learning algorithms and provided health information. 
    It is not a substitute for professional medical advice, diagnosis, or treatment. 
    Always consult with a qualified healthcare provider for any health concerns.
    """)

# ==================== MODEL INFO ====================
def show_model_info():
    """Show model information in sidebar"""
    with st.sidebar:
        st.markdown("## 🤖 Model Information")
        
        # Load metadata if available
        if os.path.exists('models/metadata.pkl'):
            with open('models/metadata.pkl', 'rb') as f:
                metadata = pickle.load(f)
            
            st.metric("Model Accuracy", f"{metadata['accuracy']*100:.2f}%")
            st.metric("Training Samples", f"{metadata['n_samples']:,}")
            st.metric("Number of Features", metadata['n_features'])
            st.metric("Random Forest Trees", metadata.get('n_trees', 'Unknown'))
            
            st.markdown(f"**Last Trained:** {metadata['timestamp']}")
            
            # Feature importance button
            if st.button("📊 Show Top Features"):
                st.markdown("**Top 5 Important Features:**")
                if 'feature_names' in metadata:
                    # Show first 5 features
                    for i, feature in enumerate(metadata['feature_names'][:5]):
                        st.write(f"{i+1}. {feature}")
        else:
            st.info("Model information not available. Train the model first.")
        
        st.markdown("---")
        st.markdown("### ℹ️ How It Works")
        st.markdown("""
        1. **Random Forest Algorithm:** Uses multiple decision trees
        2. **14+ Health Factors:** Analyzes lifestyle and medical data
        3. **Real-time Prediction:** Instant risk assessment
        4. **Personalized Advice:** Custom recommendations based on your inputs
        """)
        
        st.markdown("---")
        st.markdown("### 🔧 Technical Info")
        st.markdown("""
        - **Algorithm:** Random Forest Classifier
        - **Training Data:** Health & Lifestyle Dataset
        - **Features:** 14+ health indicators
        - **Output:** Risk probability (0-100%)
        """)

# ==================== MAIN APP ====================
def main():
    """Main application function"""
    
    # Load model
    model, scaler, feature_names = load_model()
    
    # Show model info in sidebar
    show_model_info()
    
    # Create input form
    input_data, predict_button = create_input_form()
    
    # Store prediction in session state
    if 'last_prediction' not in st.session_state:
        st.session_state.last_prediction = None
    
    # Handle prediction
    if predict_button and model is not None:
        with st.spinner("🔬 Analyzing your health data..."):
            try:
                # Convert input to array
                input_values = []
                
                if feature_names is not None:
                    # Use feature order from training
                    for feature in feature_names:
                        input_values.append(input_data.get(feature, 0))
                else:
                    # Use default order
                    input_values = list(input_data.values())
                
                input_array = np.array(input_values).reshape(1, -1)
                
                # Scale input
                input_scaled = scaler.transform(input_array)
                
                # Make prediction
                prediction = model.predict(input_scaled)[0]
                probability = model.predict_proba(input_scaled)[0]
                
                # Store in session state
                st.session_state.last_prediction = {
                    'prediction': prediction,
                    'probability': probability,
                    'input_data': input_data
                }
                
            except Exception as e:
                st.error(f"❌ Error during prediction: {str(e)}")
    
    # Display results if available
    if st.session_state.last_prediction is not None:
        display_results(
            st.session_state.last_prediction['prediction'],
            st.session_state.last_prediction['probability'],
            st.session_state.last_prediction['input_data'],
            {'accuracy': 0.85}  # Default accuracy if metadata not available
        )
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #6B7280; padding: 1rem; font-size: 0.9rem;'>
        <p>🏥 <strong>Health Risk Predictor</strong> | Machine Learning Application</p>
        <p><small>© 2024 Health Analytics System | For educational purposes only</small></p>
        <p><small>NOT A MEDICAL DIAGNOSIS • CONSULT HEALTHCARE PROFESSIONALS FOR MEDICAL ADVICE</small></p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()