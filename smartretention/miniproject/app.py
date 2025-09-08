#Gender -> 1 Female 0 Male
#Churn -> 1 Yes 0 No
#Scaler is exported as scaler.pkl
#Model is exported as model.pkl
#Order of the X -> 'Age', 'Gender', 'Tenure', 'MothlyCharges'

import streamlit as st  # type: ignore
import joblib # type: ignore
import numpy as np # type: ignore

# Load model and scaler
scaler = joblib.load("scaler.pkl")
model = joblib.load("model.pkl")

st.title("Churn Prediction App")
st.divider()
st.write("Please enter the values and hit the predict button for getting a prediction.")
st.divider()

# User Inputs
age = st.number_input("Enter Age", min_value=10, max_value=100, value=30)
tenure = st.number_input("Enter Tenure", min_value=0, max_value=130, value=10)
monthlycharge = st.number_input("Enter Monthly Charge", min_value=30, max_value=150)
gender = st.selectbox("Enter the Gender", ["Male", "Female"])

st.divider()

# Prediction Trigger
predictionbutton = st.button("Predict!")

st.divider()

if predictionbutton:
    gender_selected = 1 if gender == "Female" else 0
    X = [age, gender_selected, tenure, monthlycharge]
    X1 = np.array(X)
    X_array = scaler.transform([X1])
    
    prediction = model.predict(X_array)[0]
    predicted = "Yes" if prediction == 1 else "No"
    
    st.subheader(f"Predicted Churn: {predicted}")
    
    if predicted == "Yes":
        st.warning("⚠️ High risk of churn detected!")
        st.subheader("💡 Suggested Retention Strategies")

        # Strategy logic based on inputs
        if tenure < 12:
            st.markdown("- Offer **loyalty rewards or welcome discounts** to encourage staying longer.")
        if monthlycharge > 100:
            st.markdown("- Consider offering a **lower-cost or customized plan** to reduce billing pressure.")
        if age < 25:
            st.markdown("- Promote **youth-focused bundles** or offer engaging digital services.")
        if gender_selected == 1:
            st.markdown("- Use **personalized messaging**, as studies show female users respond better to tailored communications.")

        st.markdown("- Provide access to **24/7 technical support** and easy self-service portals.")
        st.markdown("- Run a **customer feedback survey** to understand pain points and act on them.")
        st.markdown("- Consider upgrading the user’s contract to include more benefits.")
        
        st.balloons()
    else:
        st.success("✅ The customer is likely to stay. Continue engagement efforts!")
else:
    st.write("Please enter the values and use the predict button.")
