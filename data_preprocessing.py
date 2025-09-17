import pandas as pd
from sklearn.preprocessing import LabelEncoder

def load_data(path='data/train.csv'):
    df = pd.read_csv(path)
    return df

def preprocess_data(df):
    df['Age'].fillna(df['Age'].median(), inplace=True)
    df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)

    le_sex = LabelEncoder()
    df['Sex'] = le_sex.fit_transform(df['Sex'])

    le_embarked = LabelEncoder()
    df['Embarked'] = le_embarked.fit_tranform(df['Embarked'])

    return df,le_sex,le_embarked


def get_features_target(df):
    features=['Pclass','Sex','Age','SibSp','Parch','Fare','Embarked']
    x = df[features]
    y = df['Survived']
    return x, y


    
