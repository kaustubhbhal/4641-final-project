import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, root_mean_squared_error, precision_score 
from linearGraphModule import plot_results
from datasplit import data_loader

# use our data loading and splitting utility to get the features for train/test
feat1, feat1_train, feat2, feat2_test = data_loader()

dataframe = pd.read_csv("gt_course_data.csv")

# data pre-processing
# TODO: move this into the actual dataset creation at some point
dataframe['course_level'] = dataframe['course'].str.extract(r'(\d)')[0].astype(float)

# one hot encode the semester values
# TODO: also move this into the dataset creation lol
#dataframe = pd.get_dummies(dataframe, columns=['semester'], drop_first=False)
#for col in dataframe.columns:
    #if col.startswith('semester_'):
        #dataframe[col] = dataframe[col].astype(int)

# clean up the dataframe to not allow the model to "cheat"
#dataframe_cleaned = dataframe.drop(columns=['gpa', 'course', 'term', 'instructor_id']).dropna()

# time based split
#traindf = dataframe_cleaned[dataframe_cleaned['year'] <= 2023]
#testdf = dataframe_cleaned[dataframe_cleaned['year'] >= 2024]

#feat1 = traindf.drop(columns=['dfw_percent'])
#feat1_train = traindf['dfw_percent']

#feat2 = testdf.drop(columns=['dfw_percent'])
#feat2_test = testdf['dfw_percent']

linearModel = LinearRegression()
linearModel.fit(feat1, feat1_train)
testing = linearModel.predict(feat2)

# model evals below here

mae = mean_absolute_error(feat2_test, testing)
print("Mean Absolute Error", mae)

rmse = root_mean_squared_error(feat2_test, testing)
print("Root Mean Squared Error", rmse)

# below is useless because we can have DFW of 0
#mape = mean_absolute_percentage_error(feat2_test, testing)
#print("Mean Absolute Percentage Error", mape)

plot_results(feat2_test, testing)
