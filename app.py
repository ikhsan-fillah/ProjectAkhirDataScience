import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
import plotly.express as px

# ========== CONFIGURATION ==========
st.set_page_config(
    page_title="Olist Review Predictor",
    page_icon="🚚",
    layout="wide"
)

# ========== LOAD MODEL ==========
@st.cache_resource
def load_model():
    model = joblib.load('olist_review_model.pkl')
    feature_names = joblib.load('feature_names.pkl')
    return model, feature_names

try:
    model, feature_names = load_model()
except:
    st.error("❌ Model tidak ditemukan! Pastikan file 'olist_review_model.pkl' ada di folder yang sama.")
    st.stop()

# ========== HEADER ==========
st.title("🚚 Olist Review Score Predictor")
st.markdown("""
**Analisis Faktor Waktu Pengiriman terhadap Skor Ulasan Pelanggan**

Aplikasi ini menggunakan **Random Forest Classifier** untuk memprediksi skor ulasan pelanggan (1-5 bintang) 
berdasarkan data waktu pengiriman di platform Olist E-Commerce.
""")

st.divider()

# ========== SIDEBAR ==========
st.sidebar.header("📊 Informasi Model")
st.sidebar.info("""
**Model:** Random Forest Classifier  
**Akurasi:** ~61.77%  
**Fitur:** 4 variabel waktu pengiriman  
**Dataset:** Olist Brazilian E-Commerce
""")

st.sidebar.header("🎯 Fitur Penting")
st.sidebar.markdown("""
1. **Delivery Delay** (43.4%)
2. **Delivery Time** (29.0%)
3. **Is Late** (23.1%)
4. **Estimate Days** (4.5%)
""")

# ========== MAIN CONTENT ==========
tab1, tab2, tab3 = st.tabs(["🔮 Prediksi Tunggal", "📦 Prediksi Batch", "📈 Statistik Model"])

# ========== TAB 1: SINGLE PREDICTION ==========
with tab1:
    st.header("Prediksi Review Score untuk 1 Pesanan")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📥 Input Data Pengiriman")
        
        delivery_time_days = st.number_input(
            "**Waktu Pengiriman Total (hari)**",
            min_value=1,
            max_value=100,
            value=12,
            help="Dari pembelian hingga barang sampai"
        )
        
        delivery_estimate_days = st.number_input(
            "**Estimasi Pengiriman (hari)**",
            min_value=1,
            max_value=100,
            value=10,
            help="Estimasi waktu pengiriman yang dijanjikan"
        )
        
        delivery_delay_days = st.number_input(
            "**Keterlambatan (hari)**",
            min_value=-30,
            max_value=100,
            value=2,
            help="Selisih antara waktu aktual dan estimasi (positif = terlambat, negatif = lebih cepat)"
        )
        
        is_late = st.selectbox(
            "**Status Keterlambatan**",
            options=[0, 1],
            format_func=lambda x: "✅ Tepat Waktu / Lebih Cepat" if x == 0 else "⚠️ Terlambat",
            help="Apakah pesanan terlambat dari estimasi?"
        )
    
    with col2:
        st.subheader("🎯 Hasil Prediksi")
        
        if st.button("🔮 PREDIKSI REVIEW SCORE", type="primary", use_container_width=True):
            # Prepare input data
            input_data = pd.DataFrame({
                'delivery_time_days': [delivery_time_days],
                'delivery_estimate_days': [delivery_estimate_days],
                'delivery_delay_days': [delivery_delay_days],
                'is_late': [is_late]
            })
            
            # Make prediction
            prediction = model.predict(input_data)[0]
            probabilities = model.predict_proba(input_data)[0]
            confidence = probabilities.max() * 100
            
            # Display result
            st.markdown("---")
            
            # Stars display
            stars = "⭐" * int(prediction)
            st.markdown(f"### {stars}")
            st.markdown(f"### Prediksi: **{int(prediction)} Bintang**")
            
            # Confidence
            st.metric("Confidence", f"{confidence:.1f}%")
            
            # Risk level
            if prediction <= 2:
                risk = "🔴 Tinggi"
                risk_color = "red"
            elif prediction == 3:
                risk = "🟡 Sedang"
                risk_color = "orange"
            else:
                risk = "🟢 Rendah"
                risk_color = "green"
            
            st.markdown(f"**Risk Level:** :{risk_color}[{risk}]")
            
            # Recommendation
            st.markdown("---")
            st.subheader("💡 Rekomendasi")
            if prediction <= 2:
                st.warning("""
                ⚠️ **PERHATIAN:** Pesanan ini berisiko mendapat review buruk!
                
                **Tindakan yang disarankan:**
                - Hubungi seller untuk konfirmasi status pesanan
                - Berikan kompensasi (voucher/diskon) untuk meminimalisir ketidakpuasan
                - Monitor pesanan secara intensif
                """)
            elif prediction == 3:
                st.info("""
                ℹ️ **MODERATE RISK:** Pesanan perlu dipantau
                
                **Tindakan yang disarankan:**
                - Follow up dengan customer tentang status pengiriman
                - Pastikan komunikasi proaktif
                """)
            else:
                st.success("""
                ✅ **BAGUS!** Pesanan diprediksi mendapat review positif
                
                **Keep it up!** Pertahankan kualitas layanan pengiriman.
                """)
            
            # Probability distribution
            st.markdown("---")
            st.subheader("📊 Distribusi Probabilitas")
            
            prob_df = pd.DataFrame({
                'Review Score': [1, 2, 3, 4, 5],
                'Probability': probabilities * 100
            })
            
            fig = px.bar(
                prob_df,
                x='Review Score',
                y='Probability',
                text='Probability',
                color='Review Score',
                color_continuous_scale='RdYlGn'
            )
            fig.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
            fig.update_layout(
                showlegend=False,
                height=300,
                yaxis_title="Probabilitas (%)"
            )
            st.plotly_chart(fig, use_container_width=True)

# ========== TAB 2: BATCH PREDICTION ==========
with tab2:
    st.header("Prediksi Review Score untuk Banyak Pesanan")
    
    st.markdown("""
    Upload file CSV dengan format berikut:
    
    | delivery_time_days | delivery_estimate_days | delivery_delay_days | is_late |
    |--------------------|------------------------|---------------------|---------|
    | 12                 | 10                     | 2                   | 1       |
    | 8                  | 10                     | -2                  | 0       |
    """)
    
    uploaded_file = st.file_uploader("Upload CSV File", type=['csv'])
    
    if uploaded_file is not None:
        try:
            # Read CSV
            batch_data = pd.read_csv(uploaded_file)
            
            st.subheader("📄 Preview Data")
            st.dataframe(batch_data.head(10))
            
            if st.button("🚀 Prediksi Semua Data", type="primary"):
                # Validate columns
                required_cols = ['delivery_time_days', 'delivery_estimate_days', 'delivery_delay_days', 'is_late']
                if not all(col in batch_data.columns for col in required_cols):
                    st.error(f"❌ File harus memiliki kolom: {', '.join(required_cols)}")
                else:
                    # Make predictions
                    predictions = model.predict(batch_data[required_cols])
                    probabilities = model.predict_proba(batch_data[required_cols])
                    
                    # Add results to dataframe
                    batch_data['predicted_review_score'] = predictions
                    batch_data['confidence'] = probabilities.max(axis=1) * 100
                    
                    # Add risk level
                    def get_risk(score):
                        if score <= 2:
                            return "High"
                        elif score == 3:
                            return "Medium"
                        else:
                            return "Low"
                    
                    batch_data['risk_level'] = batch_data['predicted_review_score'].apply(get_risk)
                    
                    # Display results
                    st.success(f"✅ Berhasil memprediksi {len(batch_data)} pesanan!")
                    
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        high_risk = len(batch_data[batch_data['risk_level'] == 'High'])
                        st.metric("🔴 High Risk", high_risk)
                    with col2:
                        medium_risk = len(batch_data[batch_data['risk_level'] == 'Medium'])
                        st.metric("🟡 Medium Risk", medium_risk)
                    with col3:
                        low_risk = len(batch_data[batch_data['risk_level'] == 'Low'])
                        st.metric("🟢 Low Risk", low_risk)
                    
                    st.subheader("📊 Hasil Prediksi")
                    st.dataframe(batch_data)
                    
                    # Download button
                    csv = batch_data.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        "📥 Download Hasil Prediksi (CSV)",
                        csv,
                        "prediction_results.csv",
                        "text/csv",
                        key='download-csv'
                    )
                    
                    # Visualization
                    st.subheader("📈 Visualisasi Hasil")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        # Distribution of predictions
                        fig1 = px.histogram(
                            batch_data,
                            x='predicted_review_score',
                            title="Distribusi Prediksi Review Score",
                            color='predicted_review_score',
                            color_continuous_scale='RdYlGn'
                        )
                        st.plotly_chart(fig1, use_container_width=True)
                    
                    with col2:
                        # Risk level distribution
                        risk_counts = batch_data['risk_level'].value_counts()
                        fig2 = px.pie(
                            values=risk_counts.values,
                            names=risk_counts.index,
                            title="Distribusi Risk Level",
                            color=risk_counts.index,
                            color_discrete_map={'High':'red', 'Medium':'orange', 'Low':'green'}
                        )
                        st.plotly_chart(fig2, use_container_width=True)
        
        except Exception as e:
            st.error(f"❌ Error: {str(e)}")

# ========== TAB 3: MODEL STATISTICS ==========
with tab3:
    st.header("📈 Statistik & Performa Model")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🎯 Metrik Model")
        metrics_data = {
            "Metrik": ["Accuracy", "Model Type", "Features", "Classes"],
            "Nilai": ["61.77%", "Random Forest", "4", "5 (1-5 stars)"]
        }
        st.table(pd.DataFrame(metrics_data))
    
    with col2:
        st.subheader("⚙️ Hyperparameters")
        params_data = {
            "Parameter": ["n_estimators", "max_depth", "criterion", "random_state"],
            "Value": ["100", "5", "gini", "42"]
        }
        st.table(pd.DataFrame(params_data))
    
    st.markdown("---")
    
    # Feature Importance
    st.subheader("📊 Feature Importance")
    
    # Get feature importance dari model
    feature_imp = pd.DataFrame({
        'Feature': feature_names,
        'Importance': model.feature_importances_
    }).sort_values('Importance', ascending=False)
    
    fig = px.bar(
        feature_imp,
        x='Importance',
        y='Feature',
        orientation='h',
        title="Tingkat Kepentingan Fitur dalam Prediksi",
        color='Importance',
        color_continuous_scale='Viridis'
    )
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("---")
    
    st.subheader("💡 Insight Bisnis")
    st.markdown("""
    **Key Findings dari Model:**
    
    1. **Keterlambatan Pengiriman (delivery_delay_days)** adalah faktor PALING berpengaruh (43.4%) terhadap review score
    2. Pelanggan yang menerima pesanan **lebih cepat dari estimasi** cenderung memberikan review lebih tinggi
    3. Status keterlambatan (is_late) memiliki dampak signifikan (23.1%) pada kepuasan pelanggan
    
    **Rekomendasi untuk Olist:**
    - Prioritaskan perbaikan sistem logistik untuk mengurangi keterlambatan
    - Implementasi early warning system untuk pesanan berisiko
    - Berikan kompensasi proaktif untuk pesanan yang terlambat
    - Monitor performa seller secara real-time berdasarkan prediksi model
    """)

# ========== FOOTER ==========
st.divider()
st.markdown("""
<div style='text-align: center; color: gray;'>
    <p>📊 Analisis Faktor Waktu Pengiriman terhadap Skor Ulasan Pelanggan | Olist E-Commerce</p>
    <p>🎓 Project Data Science - Rafly Andhika (123230202), Taura Kaka (123230217), Ikhsan Fillah (123230219)</p>
</div>
""", unsafe_allow_html=True)
