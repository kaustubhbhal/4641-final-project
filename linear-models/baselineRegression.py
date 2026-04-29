from sklearn.dummy import DummyRegressor
from datasplit import data_loader
from linearGraphModule import plot_results
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
# DOCS
# https://scikit-learn.org/stable/modules/generated/sklearn.dummy.DummyRegressor.html

# get the model params from the data loader
feat1, feat1_train, feat2, feat2_test = data_loader()

# use mean regression as baseline

meanRegression = DummyRegressor(strategy="mean")
meanRegression.fit(feat1, feat1_train)

# predictions with mean regression
predictions = meanRegression.predict(feat2)

# same errors as the linear regression model
mae = mean_absolute_error(feat2_test, predictions)
print("Baseline MAE", mae)

rmse = root_mean_squared_error(feat2_test, predictions)
print("Baseline RMSE", rmse)

# also plot the results
plot_results(feat2_test, predictions, save_name="dummy_results.png")