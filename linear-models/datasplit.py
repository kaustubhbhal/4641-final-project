import pandas as pd

def data_loader(csv_path="gt_course_data.csv"):
    dataframe = pd.read_csv(csv_path)
    dataframe = pd.get_dummies(dataframe, columns=['semester'], drop_first=False)
    for col in dataframe.columns:
        if col.startswith('semester_'):
            dataframe[col] = dataframe[col].astype(int)

    # clean up the dataframe to not allow the model to "cheat"
    dataframe_cleaned = dataframe.drop(columns=['gpa', 'course', 'term', 'instructor_id']).dropna()

    # time based split
    traindf = dataframe_cleaned[dataframe_cleaned['year'] <= 2023]
    testdf = dataframe_cleaned[dataframe_cleaned['year'] >= 2024]

    feat1 = traindf.drop(columns=['dfw_percent'])
    feat1_train = traindf['dfw_percent']

    feat2 = testdf.drop(columns=['dfw_percent'])
    feat2_test = testdf['dfw_percent']

    return feat1, feat1_train, feat2, feat2_test