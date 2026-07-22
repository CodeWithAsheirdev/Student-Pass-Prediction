import pandas as pd
data = pd.read_csv("Student_pass.csv")
print(data.head())
print(data.shape)
print(data.columns)

X = data[["Hours"]]
Y = data["Pass"]

from sklearn.model_selection import train_test_split
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42
)
from sklearn.linear_model import LogisticRegression
model = LogisticRegression()

model.fit(X_train, Y_train)
from sklearn.metrics import accuracy_score

Y_prediction = model.predict(X_test)
accuracy = accuracy_score(Y_test, Y_prediction)

print("Accuracy:", accuracy)

new_data = pd.DataFrame([[11]], columns= ["Hours"])
prediction = model.predict(new_data)
print(prediction)

if prediction[0] == 1:
    print("Pass")
else:
    print("Fail")