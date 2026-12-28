import streamlit as st
from config import Config


class UIComponents:
    """Reusable UI components"""
    
    @staticmethod
    def render_header():
        """Render application header"""
        st.markdown("""
        <style>
            .main-header {
                background: linear-gradient(90deg, #4F46E5 0%, #7C3AED 100%);
                padding: 20px;
                border-radius: 10px;
                color: white;
                margin-bottom: 20px;
            }
            .classification-box {
                padding: 20px;
                border-radius: 10px;
                margin: 10px 0;
                border-left: 5px solid;
            }
            .benign {
                background-color: #D1FAE5;
                border-color: #10B981;
                color: #065F46;
            }
            .malignant {
                background-color: #FEE2E2;
                border-color: #EF4444;
                color: #991B1B;
            }
        </style>
        """, unsafe_allow_html=True)
        
        st.markdown(f"""
        <div class="main-header">
            <h1>{Config.APP_ICON} {Config.APP_TITLE}</h1>
            <p>{Config.DATASET_NAME} Dataset-Trained Classifier</p>
        </div>
        """, unsafe_allow_html=True)
    
    @staticmethod
    def render_sidebar():
        """Render sidebar with info"""
        with st.sidebar:
            st.header("ℹ️ About")
            st.info(f"""
            This AI assistant uses deep learning trained on the {Config.DATASET_NAME} dataset to classify lung nodules.
            
            **Features:**
            - Binary classification (Benign/Malignant)
            - Detailed explanations
            - Risk factor analysis
            - Next steps recommendations
            
            ⚠️ **Important:** Learning project only. Not for screening, diagnosis or any clinical use.
            """)
            
            with st.expander("📊 Dataset Information"):
                st.write(f"""
                **{Config.DATASET_NAME} Dataset:**
                - {Config.TOTAL_SCANS} CT scans
                - {Config.TOTAL_NODULES} annotated nodules
                - {Config.NUM_RADIOLOGISTS} expert radiologists
                """)
            
            with st.expander("🎯 Model Performance"):
                st.write("""
                The test result recorded in the training notebook is 50.4% accuracy
                (AUC 0.504), which is no better than chance. Do not rely on this model.
                """)
    
    @staticmethod
    def render_classification_result(classification, confidence):
        """Render classification result box"""
        css_class = "benign" if classification == "Benign" else "malignant"
        icon = "✅" if classification == "Benign" else "⚠️"
        
        st.markdown(f"""
        <div class="classification-box {css_class}">
            <h2>{icon} {classification}</h2>
            <p style="font-size: 18px; margin: 0;"><strong>Confidence:</strong> {confidence}%</p>
        </div>
        """, unsafe_allow_html=True)