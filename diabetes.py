import streamlit as st
import numpy as np
import pandas as pd
import joblib

# --- 페이지 기본 설정 ---
st.set_page_config(
    page_title="당뇨병 위험도 예측 시스템",
    page_icon="🩺",
    layout="centered"
)

st.title("🩺 AI 당뇨병 위험도 예측 시스템")
st.markdown("신체 검진 데이터를 기반으로 당뇨병 발병 위험도를 분석합니다.")
st.markdown("---")

# --- 모델 및 스케일러 로드 ---
@st.cache_resource
def load_resources():
    # 파일명은 본인의 pkl 파일 이름에 맞게 수정하세요!
    model = joblib.load("diabetes_model.pkl")
    scaler = joblib.load("diabetes_scaler.pkl") 
    return model, scaler

try:
    model, scaler = load_resources()
except:
    st.error("🚨 모델 파일(pkl)을 찾을 수 없습니다. 파일명을 확인해 주세요.")

# --- 사이드바: 신체 정보 입력 ---
st.sidebar.header("📋 신체 검진 데이터 입력")

pregnancies = st.sidebar.number_input("🤰 임신 횟수", min_value=0, max_value=20, value=0, step=1)
glucose = st.sidebar.slider("🩸 공복 혈당 (Glucose)", 0.0, 300.0, 100.0, step=1.0)
blood_pressure = st.sidebar.slider("💓 이완기 혈압 (BloodPressure)", 0.0, 150.0, 70.0, step=1.0)
skin_thickness = st.sidebar.slider("📐 피부 두께 (SkinThickness)", 0.0, 100.0, 20.0, step=1.0)
insulin = st.sidebar.slider("💉 인슐린 수치 (Insulin)", 0.0, 900.0, 80.0, step=1.0)
bmi = st.sidebar.slider("🏃 체질량지수 (BMI)", 0.0, 70.0, 22.0, step=0.1)
dpf = st.sidebar.slider("🧬 당뇨 내력 가중치 (DPF)", 0.0, 3.0, 0.5, step=0.01)
age = st.sidebar.slider("🎂 나이 (Age)", 1, 120, 30, step=1)

# --- 메인 화면: 예측 및 분석 ---
st.subheader("📊 진단 결과 분석")

# 1. 입력 데이터를 데이터프레임으로 변환
input_data = pd.DataFrame(
    [[pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, dpf, age]], 
    columns=['임신 횟수', '글루코우스', '혈압', '피부두께', '인슐린', 'BMI', '당뇨내력함수', '나이']
)

# 2. 버튼 클릭 시 예측 실행
if st.button("🩺 종합 진단 시작하기", use_container_width=True):
    
    # 데이터 전처리 (스케일링) 및 예측
    input_scaled = scaler.transform(input_data)
    predicted = model.predict(input_scaled)
    prob = model.predict_proba(input_scaled)
    
    # 당뇨 확률 계산 (1일 확률)
    diabetes_prob = prob[0][1] * 100
    
    st.write("")
    
    # 결과를 보여줄 2개의 컬럼 레이아웃
    col1, col2 = st.columns(2)
    
    with col1:
        # 결과에 따른 대형 메트릭 표시
        if predicted[0] == 1:
            st.metric(label="진단 결과", value="⚠️ 당뇨 위험")
        else:
            st.metric(label="진단 결과", value="✅ 정상 (안정)")
            
    with col2:
        # 당뇨 확률 메트릭 표시
        st.metric(label="당뇨 발병 확률", value=f"{diabetes_prob:.1f} %")
        
    st.write("---")
    
    # 3. 확률에 따른 위험도 직관적 연출 (정상 / 주의 / 위험)
    if diabetes_prob >= 70:
        st.error(f"🚨 **고위험군 단계입니다.** 당뇨 확률이 {diabetes_prob:.1f}%로 매우 높습니다. 반드시 전문의와 상담 및 정밀 검사를 권장합니다.")
    elif diabetes_prob >= 40:
        st.warning(f"⚠️ **주의 단계입니다.** 당뇨 확률이 {diabetes_prob:.1f}%로 식습관 개선 및 꾸준한 혈당 관리가 필요합니다.")
    else:
        st.success(f"🎉 **안전 단계입니다.** 당뇨 확률이 {diabetes_prob:.1f}%로 수치가 안정적입니다. 지금처럼 건강을 유지해 주세요.")

# --- 하단 안내 사항 ---
st.write("")
st.caption("⚠️ 본 시스템은 머신러닝 알고리즘 기반의 예측치이며, 실제 의사의 진단 결과를 대신할 수 없습니다.")