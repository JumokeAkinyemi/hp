import streamlit as st
import joblib
import pandas as pd

# Load the model and scaler
try:
    model = joblib.load('linear_regression_model.pkl') # Attempt to load the trained model.
    scaler = joblib.load('scaler.pkl') # Attempt to load the fitted scaler.
    st.success("Model and Scaler loaded successfully!") # Display success message if loading is successful.
except FileNotFoundError:
    st.error("Error: Model or scaler files not found. Make sure 'linear_regression_model.pkl' and 'scaler.pkl' are in the same directory.") # Display error if files are not found.
    st.stop() # Stop the Streamlit app execution if files are missing.

# Streamlit App Title
st.title('🏠 House Price Prediction App') # Set the main title of the Streamlit application.

st.markdown("Enter the property details below to get a price prediction.") # Add a markdown instruction for the user.

# Input fields for features
area = st.number_input('Area (sq ft)', min_value=500, max_value=5000, value=2500) # Create a number input field for 'Area'.
bedrooms = st.slider('Number of Bedrooms', min_value=1, max_value=5, value=3) # Create a slider for 'Number of Bedrooms'.
bathrooms = st.slider('Number of Bathrooms', min_value=1, max_value=4, value=2) # Create a slider for 'Number of Bathrooms'.
floors = st.slider('Number of Floors', min_value=1, max_value=3, value=1) # Create a slider for 'Number of Floors'.
year_built = st.number_input('Year Built', min_value=1900, max_value=2023, value=2000) # Create a number input field for 'Year Built'.

if st.button('Predict Price'): # Check if the 'Predict Price' button is clicked.
    # Create a DataFrame for the input features
    input_data = pd.DataFrame({
        'Area': [area],
        'Bedrooms': [bedrooms],
        'Bathrooms': [bathrooms],
        'Floors': [floors],
        'YearBuilt': [year_built]
    }) # Create a pandas DataFrame from the user's input.

    # Scale the input data using the loaded scaler
    # Make sure the scaler was fitted only on the numerical features expected here
    scaled_input_data = scaler.transform(input_data) # Apply the loaded scaler to transform the input data.

    # Predict the price
    predicted_price = model.predict(scaled_input_data)[0] # Use the loaded model to predict the house price.

    st.subheader(f'Predicted House Price: ${predicted_price:,.2f}') # Display the predicted price in a subheader.
    st.balloons() # Display balloons for a celebratory effect.

st.markdown("**Note:** This is a simple demonstration. For a production-ready app, consider more robust error handling and feature engineering.")