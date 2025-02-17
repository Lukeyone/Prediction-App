from flask import Flask, request, render_template
import pickle
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

app = Flask(__name__)

# ------------------------------
# Load the pre-trained model and scaler
# ------------------------------
with open('model.pkl', 'rb') as model_file:
    model = pickle.load(model_file)

with open('scaler.pkl', 'rb') as scaler_file:
    scaler = pickle.load(scaler_file)

# ------------------------------
# Define the feature list expected by the model
# ------------------------------
# These are the features used during training:
features = [
    'Funding Goal', 
    'Campaign Length', 
    'Has Video?_Yes', 
    'Stretch Goals?_Yes'
]

# Suppose your training pipeline one-hot encoded dates into dummy variables for:
# - Start Month (from 2 to 12) and
# - End Fortnight (from 2 to 27)
start_month_cols = [f'Start Month_{i}' for i in range(2, 13)]
end_fortnight_cols = [f'End Fortnight_{i}' for i in range(2, 28)]
features.extend(start_month_cols)
features.extend(end_fortnight_cols)

# List of numerical features to be scaled
numerical_features = ['Funding Goal', 'Campaign Length']

# ------------------------------
# Preprocessing Function
# ------------------------------
def preprocess_user_input(user_input):
    """
    Given a dictionary of user inputs, this function:
      - Converts the dictionary to a DataFrame.
      - Processes 'Start Date' and 'End Date' to extract and one-hot encode the month and fortnight.
      - Ensures all expected feature columns exist.
      - Reorders the DataFrame columns to match the training data.
      - Scales the numerical features.
    """
    input_df = pd.DataFrame([user_input])
    
    # Process Start Date: create dummy variables for Start Month.
    if 'Start Date' in input_df.columns:
        input_df['Start Date'] = pd.to_datetime(input_df['Start Date'])
        input_df['Start Month'] = input_df['Start Date'].dt.month
        start_month_dummies = pd.get_dummies(input_df['Start Month'], prefix='Start Month')
        input_df = pd.concat([input_df, start_month_dummies], axis=1)
        input_df.drop(['Start Date', 'Start Month'], axis=1, inplace=True)
    
    # Process End Date: create dummy variables for End Fortnight.
    if 'End Date' in input_df.columns:
        input_df['End Date'] = pd.to_datetime(input_df['End Date'])
        input_df['End Fortnight'] = ((input_df['End Date'].dt.dayofyear - 1) // 14) + 1
        end_fortnight_dummies = pd.get_dummies(input_df['End Fortnight'], prefix='End Fortnight')
        input_df = pd.concat([input_df, end_fortnight_dummies], axis=1)
        input_df.drop(['End Date', 'End Fortnight'], axis=1, inplace=True)
    
    # Ensure that every expected feature is present; if not, add it with a value of 0.
    for feat in features:
        if feat not in input_df.columns:
            input_df[feat] = 0

    # Reorder columns to match the training order.
    input_df = input_df[features]
    
    # Scale the numerical features.
    input_df[numerical_features] = scaler.transform(input_df[numerical_features])
    
    return input_df

# ------------------------------
# Flask Routes
# ------------------------------
@app.route('/')
def home():
    # Render the input form (index.html in the templates folder)
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Retrieve form data (note that the form no longer asks for Campaign Length)
        funding_goal = float(request.form['FundingGoal'])
        has_video = int(request.form.get('HasVideo', 0))
        stretch_goals = int(request.form.get('StretchGoals', 0))
        start_date = request.form['StartDate']
        end_date = request.form['EndDate']
        
        # Calculate campaign length automatically from the entered dates
        start_dt = pd.to_datetime(start_date)
        end_dt = pd.to_datetime(end_date)
        campaign_length = (end_dt - start_dt).days
    except Exception as e:
        return f"Error in processing input: {e}"
    
    # Build the user input dictionary
    user_input = {
        'Funding Goal': funding_goal,
        'Campaign Length': campaign_length,  # calculated automatically
        'Has Video?_Yes': has_video,
        'Stretch Goals?_Yes': stretch_goals,
        'Start Date': start_date,  # these will be used to derive dummy variables
        'End Date': end_date
    }
    
    # Preprocess the input and get a prediction probability
    input_df = preprocess_user_input(user_input)
    probability = model.predict_proba(input_df)[0][1]
    
    # Render the result page with the predicted probability
    return render_template('result.html', probability=probability)

# ------------------------------
# Run the Flask App
# ------------------------------
if __name__ == '__main__':
    # use_reloader=False avoids socket errors on Windows.
    app.run(debug=True, use_reloader=False)
