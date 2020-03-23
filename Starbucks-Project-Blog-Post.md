# Project Goal
Based on simulated data that mimics customer behavior on the Starbucks rewards mobile app, this project is going to analysis and determine which demographic groups respond best to which offer type. Also based on the data, we can determine which offer is best for a given customer. With that, we can save cost on offers which no need to push (save SMS fee for example), and better design the offers by understanding our customers. So the project mainly contains 2 parts:
* **A. Analysis part:** analysis data to get some insights on which demographic groups respond best to which offer type.
* **B. Modeling Part:** build model to determine which offer is best for a given customer.

# Data Sets
The data is contained in three files:
* portfolio.json - containing offer ids and meta data about each offer (duration, type, etc.)
* profile.json - demographic data for each customer
* transcript.json - records for transactions, offers received, offers viewed, and offers completed

More explanation about the data, please refer to the Jupyter Notebook.

# A. Analysis part
## Clean the Data:
Before this part, I deal with the datasets to clean the data first for later analysis. The cleaning part contains:
* Clean the data: deal with transcript.value - this is to convert json type data into columns based on the object names. So we can easily process data later. 
* Refine portfolio and profile table for later use - this is mainly to categorize user profile into different categories which can represent demographic groups. 

## Process Data:
After clean the data, we can process the data for analysis now. The question I got in mind includes:
* How did people response to the offer? 
* Who is interested in which offer?
* Whose behavior was effected by the offer? In another word, does offer can drive user transactions?
...................

To find the answers, I need to process the data into some format which can be analyzed. I designed 3 tables which can be used later. The detail calculation process can be found in Jupyter Notebook. Here I just highlight some point for each table. 
### 1. Calculate whether each person was effected by each offer (Multi Reaction).
one person can receive one offer for many times, but not act the same each time, so this table record each reaction.
![](https://github.com/VickieL/DSND_Starbucks_Project/blob/master/pictures/1.%20Calculate%20whether%20each%20person%20was%20effected%20by%20each%20offer%20(Multi%20Reaction).png)

Note:
* each offer has a duration period, all behavior (view, use, order) happened outside the duration period, I consider not effected. 
* as the data doesn't distinguish each offer session (if one user received and viewed the same offer_id many times, we don't exactly know which view is on which push). So here we just use duration period to calculate once a view is happened during the duration period after receive_time, we consider this view for that time push is valid. This logic apply to offer use and transaction as well. However, the better way to define the data is to add offer session_id to track the user behavior more exactly. 
* once we have is_viewed (offer been viewed), is_used(offer been used), has_trans(has transaction during offer duration period), offer_type for each offer received, we can decide whether this offer push effect user by below logic:
![](https://github.com/VickieL/DSND_Starbucks_Project/blob/master/pictures/is_effect_logic.png)

### 2. Calculate whether each person was effected by each offer (Summarized Reaction).
one person can receive one offer for many times, but not act the same each time, so this table summarized each reaction to get the average effect_score. i.e. if a person receive the same offer 3 times, effected 2 times, then the effect_score = 2/3. 
![](https://github.com/VickieL/DSND_Starbucks_Project/blob/master/pictures/2.%20Calculate%20whether%20each%20person%20was%20effected%20by%20each%20offer%20(Summarized%20Reaction).png)

### 3. Transaction distribution for each person, how many transactions were effected by offer.
![](https://github.com/VickieL/DSND_Starbucks_Project/blob/master/pictures/3.%20Transaction%20distribution%20for%20each%20person%2C%20how%20many%20transactions%20were%20effected%20by%20offer.png)

Note:
* The data source doesn't have unique transaction_id, we need to create trans_id first. (because same person, same time, same amount could appear more than once)
* One transaction could happened during multiple offer duration period.
* To decide whether a transaction is effected by offer, we need to consider both is_effect and in_valiperd(is in duration period) - both equals 1 can be considered effected. 
* Once we get decision on each trans_id, we can summarize the transactions for each person (in user_summary data frame)

## Data Exploring and Insights:
After processing the data, I did some analysis on the data using Excel (I'm quite familiar with Excel, so I choose this tool to analyze data) and got some insights:
* Overall, effected order amount is higher than no effected order amount, which means offer improves the amount per each order. 
![](https://github.com/VickieL/DSND_Starbucks_Project/blob/master/pictures/analysis_gender.png)
* Females are more effected by the offer, because their effect order % (effected trans#/total trans#) is higher than males. 
* Males spend less money per person, but they have nearly the same trans# per person, which means males spend less money on each trans.
![](https://github.com/VickieL/DSND_Starbucks_Project/blob/master/pictures/analysis_age.png)
* Older customers spend more money per person. Customers under 40 year old are less effected by offer, more older customers get more effected. 
![](https://github.com/VickieL/DSND_Starbucks_Project/blob/master/pictures/analysis_income.png)
* More income customer has, more easily they were effected by offer.
* Higher income customers have higher "amount per person", less "avg order count". They spend more money on each trans. 
* However, in the highest income group, "avg order amount(not effected)" even > "avg order amount(effected)", which means order amount doesn't effected by offer. This might because they already spend more money on each order, offers actually help them to save some money. This might let us think about, if we doesn't push offers to those highest income customer, will they reduce the order frequency? If not, we don't necessarily give them any offer...This could be another exam test in the real word. 
* Also, no matter gender, age or income, customers who are missing those information are less effected by offer. This might due to customers who fill those information have more loyalty. 
----
# B. Modeling part
In the modeling part, I built 2 models, and finally use these 2 models to decide whether we push offer to a new customer, and which offer is best for him/her:
## 1. Model 1: Use machine learning to predict whether a customer will be effected by an offer.
In model 1, I use these steps to build the model:
### 1.1 Preparing Data：
Before data can be used as input for machine learning algorithms, it often must be cleaned, formatted, and restructured — this is typically known as preprocessing. There might be some qualities about certain features that must be adjusted. This preprocessing can help tremendously with the outcome and predictive power of nearly all learning algorithms.

Based on previous processed table (offer_received),  adding customer and offer attributes data, to get records on each offer received by what customers and whether this offer effected this user at that time. (as features and target data)

During the preparing stage, I used below steps:
* **Investigating the dataset to see how many records fit into either group (effected, Not_effected).**

I got this result: Percentage of effected records: 45.39376220879164%
Seems the data distribution is ok, individuals in effected group and not_effected group are balance. 

* Split the data into **features and target label**.
   * Feature data: 'age','gender','income','membr_days','duration','difficulty','reward','offer_type'
   * Target data: 'is_effect'

* **One-hot encode** 'gender' and 'offer_type' using pandas.get_dummies().

'gender' and 'offer_type' features are object type (non-numeric), but learning algorithms expect input to be numeric, which requires that non-numeric features be converted to numeric. I use pandas.get_dummies() to perform one-hot encoding on the 'gender' and 'offer_type' data.

* **Deal with NaN values.**

Check the data set to see if there are NaN values:
```
features_onehot.isnull().sum(axis=0)
effect_raw.isnull().sum(axis=0)
```
Then I find the 'income' feature has some NaN values. So I use mode value to replace all NaN values. 
```
values = {'income': income_mode}
features_no_na = features_onehot.fillna(value=values)
```

 * **Normalizing Numerical Features**

Because normalization ensures that each feature is treated equally when applying supervised learners. I use sklearn.preprocessing.MinMaxScaler to normalize the numerical features ('age', 'membr_days', 'income', 'duration', 'difficulty','reward') between 0 and 1.  Note that once scaling is applied, observing the data in its raw form will no longer have the same original meaning.

* **Split the data into training and testing sets**:
   * Training set has 61021 samples.
   * Testing set has 15256 samples.

### 1.2 Building and Evaluating Model Performance：

In this section, I will investigate four different algorithms, and determine which is best at modeling the data. Three of these algorithms will be supervised learners, and the fourth algorithm is a naive predictor.

Before investigating algorithms, I need to **define Metrics **for evaluating model performance. As I learned before, we usually use **accuracy** as a metric for evaluating a particular model's performance. Additionally, identifying someone that does not be effected by offer as someone who does would be detrimental to Starbucks, since they are looking to find customers who are easily effected by offer (no need to sent offer to those who are not interested). Therefore, a model's ability to precisely predict customers who will be effected by offer is more important than the model's ability to recall those customers. We can use **F-beta score** as a metric that considers both precision and recall.

#### 1.2.1 Naive Predictor
If we chose a model that always predicted a record as "effected", what would that model's accuracy and F-score be on this dataset? I use the method below and assign the results to 'accuracy' and 'fscore' to be used later.
```
TP = np.sum(effect_raw)
FP = effect_raw.count() - TP
TN = 0
FN = 0
accuracy = (TP+TN)/effect_raw.count()
recall = TP/(TP+FN)
precision = TP/(TP+FP)

# Calculate F-score using the formula above for beta = 0.5 and correct values for precision and recall.
beta = 0.5
fscore = (1+beta*beta)*(precision*recall)/(beta*beta*precision + recall)
```
Naive Predictor Result: [Accuracy score: 0.4539, F-score: 0.5096]

**NOTE** This naive predictor will be used **as benchmark model**.

#### 1.2.2 Supervised Learning Models

I choose below 3 algorithms to perform the model and see which is the best. These 3 can all be used to classify and predict data in categories. 
   * Support Vector Machines (SVM)
   * Gaussian Naive Bayes (GaussianNB)
   * Logistic Regression

After choosing models, we need to **Creating a Training and Predicting Pipeline** to train the data using input algorithm (as an input parameter) and predict data to see the model result. We can do this one by one, but building a pipeline will save much code and make the steps more clearly.
This step code can be seen in the section "# 1.2.2 Creating a Training and Predicting Pipeline" in jupyter notebook.

Then I will use the Pipeline to evaluation different model's performance. As I learned from previous lessons, I implement the model evaluation as following:
   * Import the three supervised learning models I've chosen above.
   * Initialize the three models and store them in 'clf_A', 'clf_B', and 'clf_C'. Use a common 'random_state' in the algorithms to make sure the results to be reproducible.
   * Use the default settings for each model — I will tune one specific model later.
   * Calculate the number of records equal to 1%, 10%, and 100% of the training data. Store those values in 'samples_1', 'samples_10', and 'samples_100' respectively. This will help me find out how the performance will be based on different size of training data.

I got this result (this visualization method is learned from previous courses):
![](https://github.com/VickieL/DSND_Starbucks_Project/blob/master/pictures/Performance_Metrics_for_3_models.png)

Then I need to choose the Best Model algorithm from the result:
* LinearSVC has the highest F Score on the training subset, but almost the same score as Logistic Regression in testing set. Logistic Regression's accuracy is higher when 1% or 10% of the testing data is used.
* GaussianNB is the fastest in training, but slowest in prediction. LinearSVC cost most time when training, but fewest time when prediction. Logistic Regression perform best on time when using 100% of model predicting. 
* From the result, looks like GaussianNB is not suitable for the data - cost too much time during training but the worst accuracy and F-score. 
* LinearSVC and LogisticRegression's accuracy and F-score result is pretty much similar, but consider the training time (LinearSVC is much longer than Logistic Regression), Logistic Regression looks better overall.

**So I choose Logistic Regression.**

After chosen the model algorithms, I will fine tune the chosen model by trying different parameters. Here I use grid search (GridSearchCV) to do that. The implementation steps are:
* Import sklearn.model_selection.GridSearchCV and sklearn.metrics.make_scorer.
* Initialize the classifier I've chosen (Logistic Regression) as before and store it in clf.
* Create a dictionary of parameters I wish to tune for the chosen model.
```
parameters = {'class_weight': [None,'balanced',{0:0.2,1:0.8},{0:0.45,1:0.55},{0:0.48,1:0.52},{0:0.5,1:0.5},{0:0.52,1:0.48},{0:0.55,1:0.45},{0:0.58,1:0.42},{0:0.6,1:0.4}], 
              'solver': ['liblinear', 'newton-cg', 'lbfgs', 'saga'],
             'max_iter':[200, 500]}
```
* Make an fbeta_score scoring object using make_scorer(fbeta_score, beta=0.5)
* Perform grid search on the classifier clf using the 'scorer', and store it in grid_obj.
* Fit the grid search object to the training data (X_train, y_train), and store it in grid_fit.
* Get the best estimator for the Optimized model and store it in best_clf.
* Make predictions using the Unoptimized and Optimized model
![](https://github.com/VickieL/DSND_Starbucks_Project/blob/master/pictures/unoptimized_optimized_model.png)

From the result we can see, the optimized model result has a little bit improvement. Even though, the score is not that ideal, possibly because we don't have enough features or enough user behaviors to predict the result more accurately. So in the real word, we could 1) gather more features which might impact user decisions to add into this model; 2)collect more user behavior & interaction data. 

However, this result higher than the benchmark model (Naive Predictor Result we calculated before). So I will continue use this model (best_clf) in later prediction. 

------ till now, Model 1 building has been finished ----


## 2. Model 2: Build heuristics model that determine what offer we should send to customer.
In Model 2, the steps are simple:
* 3.1 Create a table to summarize how each user group (base on their demographics) response to each offer.
![](https://github.com/VickieL/DSND_Starbucks_Project/blob/master/pictures/model2_table.png)
* 3.2 Select an offer which can be recommend to sent to customer (only 1 offer will be selected finally)\
Some notice in this step:
 * I define 'effect_rate' = 'is_effect' / 'is_receive' (within all received offers, how many % was effected)
 * I define 'effect_score' = 'effect_rate' * 'is_receive'. (consider different offer might have same 'effect_rate', the more times we sent this offer, the more rate% number could be trusted. 
 * 'effect_rate' should be bigger than 50%, then that offer could be selected. (if < 50%, I consider this as low effected, shouldn't be selected. Of course, we can edit the threshold if needed)
 * select the offer which has max 'effect_score'. If 2 offers both have max 'effect_score', choose the first one.

------ Model 2 building has been finished ----

## Using the models:
Here I design a process to combine the result from Model 1 and Model 2, and finally decide whether we should send offer to the customer, and what offer should be sent.
If there is a new customer with demographics information, the process is this:
![](https://github.com/VickieL/DSND_Starbucks_Project/blob/master/pictures/model_process.png)

# Conclusion:
### Project Summary:
* During the project, I use 2 different ways (model) for predict whether a customer will be effected by which offer. The final decision will be made by using the combination of these 2 models.
* One difficult I find from the project is when I first only use Model 1, I cannot decide a single offer for a specific customers, because the Model 1 result could predict this customers will be effected by multiple offer. So I cannot identify which one is better. Use combination of multiple model result to get final decision could be a better way to deal with problems. This method is also useful in real world projects. 
* Another interesting thing during this project is how to define customers are effected. This is critical to the result. I spend some time to figure out different situations, I draw some charts/tables in my draft paper, and summarize the situations into a table, then to code. Sometimes drawing some charts can help me get my ideas into shape. 

### Improvement thoughts in future:
* In the transcript log, there is no session id to identify each offer sent and the activities happen after each session. I can only identify view/use action based on duration time, but this is not precise. A better way is label each offer with different activities, such as use "offer_code" as an unique code for each offer which sent to customers, and if customer viewed that offer, the view activity will be tagged on this "offer_code", so does the use and transaction activities. This will be more precise when collecting data.
* The data sets are still very limited, we can explore more data to improve the Model1 result.
* During data exploring, I found offers might be sent to users based on their joined date, this could be one reason why member_days become an important feature. However, this might misleading the model result. We might need to collect more interaction data no matter their joined date. 
* In real word, we can turning different strategy and threshold in the modeling process part based on the push result. We can also build A/B Testing exam for different strategies. 
* Overall, this project can be improved a lot in real word based on different situations.  
