

import streamlit as st
import requests




# st.sidebar.title("📂 Upload Dataset")
# file_uploader = st.sidebar.file_uploader("Upload your dataset file", type=["csv", "xlsx"])

# page_bg_img = """
# <style>
# [data-testid="stAppViewContainer"] {
#     background-image: url("https://i.pinimg.com/1200x/a7/67/75/a7677540dd2663fc0be949adbba20b45.jpg");
#     background-size: cover;
#     background-position: center;
#     opacity: 1;
# }
# [data-testid="stHeader"] {
#     background: rgba(0,0,0,0);
# }
# [data-testid="stSidebar"] {
#     background: rgba(255,255,255,1);
# }
# </style>
# """

# Mian page:

st.title("GDP Growth Rate Prediction and Analysis")

st.markdown("* Enter the feature values below to predict GDP growth rate")

with st.container():
    col1, col2 = st.columns(2)
    with col1:
        Country = st.selectbox("Select Country", ["Australia", "Canada", "China", "Germany", "Hong Kong", "India", "Ireland", "Israel", "Italy", "Japan", "South Korea", "Nepal", "New Zealand", "Norway", "Singapore", "Switzerland", "United Kingdom", "United States" ])
        Year = st.number_input("Year", min_value=1960, max_value=2099, step=1)
        Export_value = st.number_input("Export Value (Billion $)", min_value=0.0, step=0.1)
        Import_value = st.number_input("Import Value (Billion $)", min_value=0.0, step=0.1)
    
    with col2:
        Population = st.number_input("Population", min_value=0.0, step=1000.0)
        foreign_direct_investment = st.number_input("Foreign Direct Investment (% of GDP)", min_value=0.0, step=0.1)
        gross_capital_formation = st.number_input("Gross Capital Formation (in Billion $)", min_value=0.0, step=100.0)
        

# predict_button = st.button("predict GDP Growth Rate", type="primary")
if st.button("predict" , type="primary"):
    response = requests.post("http://127.0.0.1:8000/predict", json={
    "country_name": Country,
    "year": Year,
    "exports": Export_value,
    "imports": Import_value,
    "population": Population,
    "fdi": foreign_direct_investment,
    "gcf": gross_capital_formation
})
    



    if response.ok:
        try:
            result = response.json()
            st.success(f"Prediction: {result['predicted_gdp_growth']:.2f}%")
        except Exception as e:
            st.write("Raw response:", response.text)
    else:
        st.error(f"Backend error {response.status_code}: {response.text}")
























