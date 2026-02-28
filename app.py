from flask import Flask, render_template, request
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
import joblib

app = Flask(__name__)

# Load dataset
df = pd.read_csv("data/train_energy_data.csv")

# Encoding categorical columns
le_building = LabelEncoder()
le_day = LabelEncoder()

df['Building Type'] = le_building.fit_transform(df['Building Type'])
df['Day of Week'] = le_day.fit_transform(df['Day of Week'])

# Features and target
X = df[['Building Type', 'Square Footage',
        'Number of Occupants',
        'Appliances Used',
        'Average Temperature',
        'Day of Week']]

y = df['Energy Consumption']

# Train model
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X, y)
import matplotlib.pyplot as plt

# Feature Importance
importances = model.feature_importances_
features = X.columns

plt.figure()
plt.bar(features, importances)
plt.xticks(rotation=45)
plt.title("Feature Importance")
plt.tight_layout()
plt.savefig("static/feature_importance.png")
plt.close()
threshold = df['Energy Consumption'].mean()

joblib.dump(model, "energy_model.pkl")

from sklearn.metrics import r2_score

# Check training accuracy
y_pred = model.predict(X)
score = r2_score(y, y_pred)

print("Model R2 Score:", score)

# Load test dataset
test_df = pd.read_csv("data/test_energy_data.csv")

test_df['Building Type'] = le_building.transform(test_df['Building Type'])
test_df['Day of Week'] = le_day.transform(test_df['Day of Week'])

X_test = test_df[['Building Type', 'Square Footage',
                  'Number of Occupants',
                  'Appliances Used',
                  'Average Temperature',
                  'Day of Week']]

y_test = test_df['Energy Consumption']

# Predict on test data
y_test_pred = model.predict(X_test)

test_score = r2_score(y_test, y_test_pred)

print("Test R2 Score:", test_score)

@app.route('/', methods=['GET', 'POST'])
def home():
    prediction = None
    alert = None   # ← ADD THIS
    alert_class=None

    if request.method == 'POST':
        building = le_building.transform([request.form['building']])[0]
        square = float(request.form['square'])
        occupants = int(request.form['occupants'])
        appliances = int(request.form['appliances'])
        temp = float(request.form['temp'])
        day = le_day.transform([request.form['day']])[0]

        input_data = [[building, square, occupants,
                       appliances, temp, day]]

        prediction = model.predict(input_data)[0]

        # 🔥 ADD ALERT HERE
        if prediction > threshold:
            alert = "High Energy Consumption"
            alert_class = "high"
        else:
            alert = "Normal Energy Consumption"
            alert_class = "normal"

    return render_template("index.html",
                       prediction=prediction,
                       alert=alert,
                       alert_class=alert_class,
                       threshold=round(threshold,2))
if __name__ == "__main__":
    app.run(debug=True)