import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import json
import os

# Page Config
st.set_page_config(
    page_title="Cross-Validation Explorer | Elite Edition",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Cyber-Glassmorphism UI
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');

    :root {
        --primary: #00f2fe;
        --secondary: #4facfe;
        --bg-dark: #0a0b10;
        --card-bg: rgba(255, 255, 255, 0.05);
        --glass-border: rgba(255, 255, 255, 0.1);
        --text-glow: 0 0 10px rgba(0, 242, 254, 0.5);
    }

    .stApp {
        background: radial-gradient(circle at top right, #1a2a6c, #b21f1f, #fdbb2d);
        background-attachment: fixed;
        font-family: 'Outfit', sans-serif;
    }

    [data-testid="stSidebar"] {
        background: rgba(10, 11, 16, 0.8) !important;
        backdrop-filter: blur(20px);
        border-right: 1px solid var(--glass-border);
    }

    .glass-card {
        background: var(--card-bg);
        backdrop-filter: blur(15px);
        border: 1px solid var(--glass-border);
        border-radius: 20px;
        padding: 2rem;
        margin-bottom: 2rem;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
        transition: transform 0.3s ease;
    }

    .glass-card:hover {
        transform: translateY(-5px);
        border-color: var(--primary);
    }

    h1, h2, h3 {
        color: white !important;
        font-weight: 700 !important;
        letter-spacing: -0.02em;
    }

    .stMetric {
        background: rgba(255, 255, 255, 0.03);
        padding: 15px;
        border-radius: 15px;
        border: 1px solid var(--glass-border);
    }

    .stButton>button {
        background: linear-gradient(45deg, var(--secondary), var(--primary)) !important;
        color: white !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 0.6rem 2rem !important;
        font-weight: 600 !important;
        text-transform: uppercase;
        letter-spacing: 1px;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 15px rgba(0, 242, 254, 0.3) !important;
    }

    .stButton>button:hover {
        transform: scale(1.05) !important;
        box-shadow: 0 6px 20px rgba(0, 242, 254, 0.5) !important;
    }

    /* Animation */
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(20px); }
        to { opacity: 1; transform: translateY(0); }
    }
    .animate-in {
        animation: fadeIn 0.8s ease-out forwards;
    }
</style>
""", unsafe_allow_html=True)

# Helper function to load results
def load_data():
    try:
        with open('cv_results.json', 'r') as f:
            cv_results = json.load(f)
        model = joblib.load('model_pipeline.pkl')
        return cv_results, model
    except FileNotFoundError:
        return None, None

def main():
    cv_results, model = load_data()

    if not cv_results:
        st.error("Model artifacts not found. Please run `train_model.py` first.")
        return

    # Sidebar
    with st.sidebar:
        st.title("⚙️ Parameters")
        st.write("Adjust input values to test the model prediction.")
        
        inputs = []
        for feature in cv_results['feature_names']:
            val = st.number_input(f"{feature.replace('(cm)', '').strip().title()}", value=5.0)
            inputs.append(val)
        
        predict_btn = st.sidebar.button("🔮 Predict Species")

    # Main Content
    st.markdown('<div class="animate-in">', unsafe_allow_html=True)
    st.title("🧪 Cross-Validation Explorer")
    st.markdown("#### *Elite Machine Learning Performance Analytics*")
    
    # Hero Section - Metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Mean Accuracy", f"{cv_results['mean_accuracy']:.2%}")
    with col2:
        st.metric("F1 Score", f"{cv_results['f1_score']:.2f}")
    with col3:
        st.metric("Precision", f"{cv_results['precision']:.2f}")
    with col4:
        st.metric("CV Std Dev", f"{cv_results['std_accuracy']:.4f}")

    # Visualization Section
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.subheader("📊 5-Fold Cross-Validation Performance")
    
    df_cv = pd.DataFrame({
        'Fold': [f'Fold {i+1}' for i in range(len(cv_results['fold_accuracies']))],
        'Accuracy': cv_results['fold_accuracies']
    })

    fig = px.line(df_cv, x='Fold', y='Accuracy', markers=True, 
                 title="Accuracy per Fold",
                 template="plotly_dark",
                 color_discrete_sequence=[os.environ.get('PRIMARY_COLOR', '#00f2fe')])
    
    fig.update_layout(
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        xaxis_gridcolor='rgba(255,255,255,0.1)',
        yaxis_gridcolor='rgba(255,255,255,0.1)',
        margin=dict(l=20, r=20, t=50, b=20)
    )
    st.plotly_chart(fig, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    # Prediction Result
    if predict_btn:
        input_data = np.array([inputs])
        prediction_idx = model.predict(input_data)[0]
        prediction_proba = model.predict_proba(input_data)[0]
        species = cv_results['target_names'][prediction_idx]
        
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.subheader("🎯 Prediction Result")
        
        res_col1, res_col2 = st.columns([1, 2])
        with res_col1:
            st.markdown(f"### Predicted Species: \n ## **{species.title()}**")
        
        with res_col2:
            prob_df = pd.DataFrame({
                'Species': [s.title() for s in cv_results['target_names']],
                'Probability': prediction_proba
            })
            fig_prob = px.bar(prob_df, x='Probability', y='Species', orientation='h',
                             color='Probability', color_continuous_scale='Viridis',
                             template="plotly_dark")
            fig_prob.update_layout(height=180, showlegend=False, 
                                 plot_bgcolor='rgba(0,0,0,0)',
                                 paper_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig_prob, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # Explanation Section
    with st.expander("📚 What is Cross-Validation?"):
        st.write("""
        Cross-validation is a statistical method used to estimate the skill of machine learning models. 
        In this app, we use **5-Fold Stratified Cross-Validation**:
        1. The dataset is split into 5 equal parts (folds).
        2. The model is trained on 4 parts and tested on the 5th part.
        3. This process is repeated 5 times, each time using a different fold as the test set.
        4. The final score is the average of performance across all 5 folds.
        
        *This ensures our model generalizes well to unseen data and isn't just "overfitting" to a specific train-test split.*
        """)

    st.markdown('</div>', unsafe_allow_html=True)

if __name__ == "__main__":
    main()