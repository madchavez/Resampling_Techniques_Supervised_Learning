# Resampling Strategies for Imbalanced Classification:  
## An Empirical Benchmark Across Linear, Distance-Based, and Tree-Based Models

This study evaluates the effect of common resampling strategies on imbalanced binary classification by benchmarking multiple classifiers—including linear models, distance-based methods, tree learners, and ensemble techniques under a consistent hold-out evaluation framework. Performance is assessed using accuracy, recall, F1-score, ROC-AUC, and area under the precision-recall curve (AUPRC), with emphasis on AUPRC due to class imbalance. Results show that resampling effectiveness is strongly model-dependent: tree-based ensembles, particularly XGBoost and Random Forest, benefit most from moderate oversampling (SMOTE or SMOTETomek), achieving the highest overall AUPRC, while linear margin-based models (Logistic Regression and linear SVM) perform best on the original or lightly oversampled data. Distance-based methods such as KNN favor data cleaning via Tomek links rather than synthetic sample generation, and random undersampling consistently degrades precision despite high recall. Overall, the findings demonstrate that no single resampling technique is universally optimal, and that aligning resampling strategy with classifier characteristics is critical for effective imbalanced learning.

## Background

This notebook presents an informal, empirical exploration of several supervised machine learning classification models, namely K-Nearest Neighbors (KNN), Support Vector Machines (SVM), Logistic Regression, Decision Trees, Random Forests, and Gradient Boosting, and how their performance changes under different class resampling strategies. The focus is on practical behavior rather than formal statistical inference, with the goal of understanding how commonly used imbalance-handling techniques interact with different model families.

Class imbalance is a recurring issue in applied classification problems such as fraud detection, anomaly identification, and rare-event prediction, where minority-class observations are both scarce and often of primary interest. In such settings, models trained on the original data distribution tend to favor the majority class, producing deceptively high accuracy while underperforming on minority detection. To mitigate this, data-level resampling methods are frequently applied. However, these techniques can alter the geometry of the feature space in ways that affect classifiers differently, sometimes improving recall at the expense of precision or overall calibration.

The resampling techniques evaluated in this notebook include Random Oversampling (ROS), Random Undersampling (RUS), Synthetic Minority Oversampling Technique (SMOTE), Adaptive Synthetic Sampling (ADASYN), undersampling via Tomek Links, and a hybrid SMOTE and Tomek Links approach. Performance is assessed using both threshold-dependent metrics (accuracy, recall, F1-score) and ranking-based metrics (ROC-AUC and AUPRC), with particular emphasis on precision and recall behavior due to class imbalance. Rather than identifying a universally optimal method, this exploration aims to highlight model-dependent trade-offs and provide practical insight into how resampling choices influence classifier performance in imbalanced learning scenarios.

## The dataset    

“The dataset contains transactions made by credit cards in September 2013 by European cardholders. This dataset presents transactions that occurred in two days, where we have 492 frauds out of 284,807 transactions. The dataset is highly unbalanced, the positive class (frauds) account for 0.172% of all transactions” (Machine Learning Group – ULB, 2013)."

This dataset was taken from Kaggle at the following link:
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Time</th>
      <th>V1</th>
      <th>V2</th>
      <th>V3</th>
      <th>V4</th>
      <th>V5</th>
      <th>V6</th>
      <th>V7</th>
      <th>V8</th>
      <th>V9</th>
      <th>...</th>
      <th>V21</th>
      <th>V22</th>
      <th>V23</th>
      <th>V24</th>
      <th>V25</th>
      <th>V26</th>
      <th>V27</th>
      <th>V28</th>
      <th>Amount</th>
      <th>Class</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>0.0</td>
      <td>-1.359807</td>
      <td>-0.072781</td>
      <td>2.536347</td>
      <td>1.378155</td>
      <td>-0.338321</td>
      <td>0.462388</td>
      <td>0.239599</td>
      <td>0.098698</td>
      <td>0.363787</td>
      <td>...</td>
      <td>-0.018307</td>
      <td>0.277838</td>
      <td>-0.110474</td>
      <td>0.066928</td>
      <td>0.128539</td>
      <td>-0.189115</td>
      <td>0.133558</td>
      <td>-0.021053</td>
      <td>149.62</td>
      <td>0</td>
    </tr>
    <tr>
      <th>1</th>
      <td>0.0</td>
      <td>1.191857</td>
      <td>0.266151</td>
      <td>0.166480</td>
      <td>0.448154</td>
      <td>0.060018</td>
      <td>-0.082361</td>
      <td>-0.078803</td>
      <td>0.085102</td>
      <td>-0.255425</td>
      <td>...</td>
      <td>-0.225775</td>
      <td>-0.638672</td>
      <td>0.101288</td>
      <td>-0.339846</td>
      <td>0.167170</td>
      <td>0.125895</td>
      <td>-0.008983</td>
      <td>0.014724</td>
      <td>2.69</td>
      <td>0</td>
    </tr>
    <tr>
      <th>2</th>
      <td>1.0</td>
      <td>-1.358354</td>
      <td>-1.340163</td>
      <td>1.773209</td>
      <td>0.379780</td>
      <td>-0.503198</td>
      <td>1.800499</td>
      <td>0.791461</td>
      <td>0.247676</td>
      <td>-1.514654</td>
      <td>...</td>
      <td>0.247998</td>
      <td>0.771679</td>
      <td>0.909412</td>
      <td>-0.689281</td>
      <td>-0.327642</td>
      <td>-0.139097</td>
      <td>-0.055353</td>
      <td>-0.059752</td>
      <td>378.66</td>
      <td>0</td>
    </tr>
    <tr>
      <th>3</th>
      <td>1.0</td>
      <td>-0.966272</td>
      <td>-0.185226</td>
      <td>1.792993</td>
      <td>-0.863291</td>
      <td>-0.010309</td>
      <td>1.247203</td>
      <td>0.237609</td>
      <td>0.377436</td>
      <td>-1.387024</td>
      <td>...</td>
      <td>-0.108300</td>
      <td>0.005274</td>
      <td>-0.190321</td>
      <td>-1.175575</td>
      <td>0.647376</td>
      <td>-0.221929</td>
      <td>0.062723</td>
      <td>0.061458</td>
      <td>123.50</td>
      <td>0</td>
    </tr>
    <tr>
      <th>4</th>
      <td>2.0</td>
      <td>-1.158233</td>
      <td>0.877737</td>
      <td>1.548718</td>
      <td>0.403034</td>
      <td>-0.407193</td>
      <td>0.095921</td>
      <td>0.592941</td>
      <td>-0.270533</td>
      <td>0.817739</td>
      <td>...</td>
      <td>-0.009431</td>
      <td>0.798278</td>
      <td>-0.137458</td>
      <td>0.141267</td>
      <td>-0.206010</td>
      <td>0.502292</td>
      <td>0.219422</td>
      <td>0.215153</td>
      <td>69.99</td>
      <td>0</td>
    </tr>
  </tbody>
</table>
<p>5 rows × 31 columns</p>
</div>



## Features
There are 28 principal components included as features in the dataset, none of which are bound. Scaling will not be performed, as different models may *'react'* differently to different preprocessing methods.

**'Time'** is in seconds, indicating time between a transaction and the first transaction in the dataset whose 'Time' value is set to 0.

**'Amount'** is the transaction amount with a lower bound of zero. Considering this data is on European cardholders, the assumption is that the amount is in Euros.

                    Time            V1            V2            V3            V4  \
    count  284807.000000  2.848070e+05  2.848070e+05  2.848070e+05  2.848070e+05   
    mean    94813.859575  1.175161e-15  3.384974e-16 -1.379537e-15  2.094852e-15   
    std     47488.145955  1.958696e+00  1.651309e+00  1.516255e+00  1.415869e+00   
    min         0.000000 -5.640751e+01 -7.271573e+01 -4.832559e+01 -5.683171e+00   
    25%     54201.500000 -9.203734e-01 -5.985499e-01 -8.903648e-01 -8.486401e-01   
    50%     84692.000000  1.810880e-02  6.548556e-02  1.798463e-01 -1.984653e-02   
    75%    139320.500000  1.315642e+00  8.037239e-01  1.027196e+00  7.433413e-01   
    max    172792.000000  2.454930e+00  2.205773e+01  9.382558e+00  1.687534e+01   
    
                     V5            V6            V7            V8            V9  \
    count  2.848070e+05  2.848070e+05  2.848070e+05  2.848070e+05  2.848070e+05   
    mean   1.021879e-15  1.494498e-15 -5.620335e-16  1.149614e-16 -2.414189e-15   
    std    1.380247e+00  1.332271e+00  1.237094e+00  1.194353e+00  1.098632e+00   
    min   -1.137433e+02 -2.616051e+01 -4.355724e+01 -7.321672e+01 -1.343407e+01   
    25%   -6.915971e-01 -7.682956e-01 -5.540759e-01 -2.086297e-01 -6.430976e-01   
    50%   -5.433583e-02 -2.741871e-01  4.010308e-02  2.235804e-02 -5.142873e-02   
    75%    6.119264e-01  3.985649e-01  5.704361e-01  3.273459e-01  5.971390e-01   
    max    3.480167e+01  7.330163e+01  1.205895e+02  2.000721e+01  1.559499e+01   
    
           ...           V21           V22           V23           V24  \
    count  ...  2.848070e+05  2.848070e+05  2.848070e+05  2.848070e+05   
    mean   ...  1.628620e-16 -3.576577e-16  2.618565e-16  4.473914e-15   
    std    ...  7.345240e-01  7.257016e-01  6.244603e-01  6.056471e-01   
    min    ... -3.483038e+01 -1.093314e+01 -4.480774e+01 -2.836627e+00   
    25%    ... -2.283949e-01 -5.423504e-01 -1.618463e-01 -3.545861e-01   
    50%    ... -2.945017e-02  6.781943e-03 -1.119293e-02  4.097606e-02   
    75%    ...  1.863772e-01  5.285536e-01  1.476421e-01  4.395266e-01   
    max    ...  2.720284e+01  1.050309e+01  2.252841e+01  4.584549e+00   
    
                    V25           V26           V27           V28         Amount  \
    count  2.848070e+05  2.848070e+05  2.848070e+05  2.848070e+05  284807.000000   
    mean   5.109395e-16  1.686100e-15 -3.661401e-16 -1.227452e-16      88.349619   
    std    5.212781e-01  4.822270e-01  4.036325e-01  3.300833e-01     250.120109   
    min   -1.029540e+01 -2.604551e+00 -2.256568e+01 -1.543008e+01       0.000000   
    25%   -3.171451e-01 -3.269839e-01 -7.083953e-02 -5.295979e-02       5.600000   
    50%    1.659350e-02 -5.213911e-02  1.342146e-03  1.124383e-02      22.000000   
    75%    3.507156e-01  2.409522e-01  9.104512e-02  7.827995e-02      77.165000   
    max    7.519589e+00  3.517346e+00  3.161220e+01  3.384781e+01   25691.160000   
    
                   Class  
    count  284807.000000  
    mean        0.001727  
    std         0.041527  
    min         0.000000  
    25%         0.000000  
    50%         0.000000  
    75%         0.000000  
    max         1.000000  
    
    [8 rows x 31 columns]


## Target Variable
The target variable "Class" are integers of "0" or negative, and "1" meaning the presence of fraud.




    Class
    0    284315
    1       492
    Name: count, dtype: int64



## Class Imbalance   
The negative class outnumbers the positive class ~577 times to one.

    577.8760162601626


## Methodology

This study follows an empirical benchmarking approach to evaluate the impact of class resampling techniques on imbalanced binary classification. A single dataset is first split into training and test sets, with the test set kept fixed and untouched by any resampling procedures to provide a consistent basis for evaluation. All resampling operations are applied exclusively to the training data to avoid information leakage.

For each resampling strategy, including no resampling (raw), Random Oversampling, Random Undersampling, SMOTE, ADASYN, Tomek Links, and the hybrid SMOTE–Tomek approach, a corresponding training dataset is constructed. A set of supervised classifiers representing different model families is then trained independently on each resampled training set. These models include linear and margin-based methods (Logistic Regression and linear SVM), distance-based methods (KNN), single-tree learners (Decision Tree), and ensemble-based methods (Random Forest and Gradient Boosting). Model hyperparameters are kept largely at their default values to emphasize comparative behavior rather than aggressive tuning.

Trained models are evaluated on the original, unmodified test set. Performance is measured using a combination of threshold-dependent metrics, including accuracy, recall, and F1-score, and threshold-independent or ranking-based metrics, namely ROC-AUC and area under the precision–recall curve (AUPRC). Given the imbalanced nature of the data, greater emphasis is placed on recall and AUPRC when comparing resampling strategies. For each model, the resampling variant achieving the highest AUPRC is identified to facilitate model-specific comparisons.

Model training artifacts are saved after each training run, and evaluation results are aggregated into a structured results table for analysis. Visual diagnostics, including recall bar charts, ROC curves, and precision–recall curves, are used to compare resampling effects both within and across model families. The methodology is intended to support exploratory analysis and qualitative comparison rather than formal statistical inference or hypothesis testing.

## Dealing with Nulls
There were no nulls found in the dataset. Adjustment was required in that aspect.




    Time      0
    V1        0
    V2        0
    V3        0
    V4        0
    V5        0
    V6        0
    V7        0
    V8        0
    V9        0
    V10       0
    V11       0
    V12       0
    V13       0
    V14       0
    V15       0
    V16       0
    V17       0
    V18       0
    V19       0
    V20       0
    V21       0
    V22       0
    V23       0
    V24       0
    V25       0
    V26       0
    V27       0
    V28       0
    Amount    0
    Class     0
    dtype: int64



The scale of this difference is visualized below. 


    
![png](ML2_Assignment2_files/ML2_Assignment2_16_0.png)
    


## Train-test split
40% of the dataset is randomly selected in a stratified way to be used as out-of-sample testing of model performance.




    Class
    0    113732
    1       191
    Name: count, dtype: int64






    Class
    0    170583
    1       301
    Name: count, dtype: int64



## Light preprocessing
Only the training dataset, composed primarily of unbound Principal Components is scaled. This prevents data leakage.

### Standard Scaler (Z-score Normalization)

Given a feature vector
$$
x = \left(x_1, x_2, \dots, x_n\right),
$$

the standardized value of observation $x_i$ is computed as
$$
z_i = \frac{x_i - \mu}{\sigma},
$$

where
$$
\mu = \frac{1}{n} \sum_{i=1}^{n} x_i
\quad \text{and} \quad
\sigma = \sqrt{\frac{1}{n} \sum_{i=1}^{n} (x_i - \mu)^2}.
$$

After transformation, the feature has mean \(0\) and standard deviation \(1\).

Source: [scikit-learn StandardScaler Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html)

### Data Visualization
PCA is performed on the entire dataset, the first two components are used to visualize the distribution of classes in two dimensions.

The helper function below takes PC's, and the target variable for visualization.

### The Train and Test datasets
As previously stated, the original dataset has a negative class (Non-fraud) that vastly outnumbers the positive class (fraud) at a ratio of ~577 to 1. This can be seen in the 2D visualization below.


    
![png](ML2_Assignment2_files/ML2_Assignment2_27_0.png)
    


### Random Oversampler (ROS)
Description from the documentation:  
"Object to over-sample the minority class(es) by picking samples at random with replacement. (scikit-learn-contrib, n.d.)"


    
![png](ML2_Assignment2_files/ML2_Assignment2_30_0.png)
    


### Random Undersampler (RUS)
Description from the documentation:
"Under-sample the majority class(es) by randomly picking samples with or without replacement."


    
![png](ML2_Assignment2_files/ML2_Assignment2_33_0.png)
    


### SMOTE and ADASYN

Description from the documentation:   
"While the RandomOverSampler is over-sampling by duplicating some of the original samples of the minority class, SMOTE and ADASYN generate new samples in by interpolation. However, the samples used to interpolate/generate new synthetic samples differ. In fact, ADASYN focuses on generating samples next to the original samples which are wrongly classified using a k-Nearest Neighbors classifier while the basic implementation of SMOTE will not make any distinction between easy and hard samples to be classified using the nearest neighbors rule. (scikit-learn-contrib, n.d.)"

### Synthetic Minority Oversampling Technique (SMOTE) in more detail:

Given a minority-class sample
$$
x_i \in \mathbb{R}^d
$$

1. Select one of its \(k\)-nearest neighbors from the same (minority) class, denoted
$$
x_{nn}
$$

2. Draw a random scalar
$$
\lambda \sim \mathcal{U}(0,1)
$$

3. Generate a synthetic point:
$$
x_{\text{new}} = x_i + \lambda \left( x_{nn} - x_i \right)
$$

As introduced by Chawla et al. (2002).


    
![png](ML2_Assignment2_files/ML2_Assignment2_37_0.png)
    


### Adaptive Synthetic Sampling (ADASYN) in more detail:

Given a minority-class sample
$$
x_i \in \mathbb{R}^d
$$

1. Compute the proportion of majority-class samples among the \(k\)-nearest neighbors of \(x_i\):
$$
r_i = \frac{\Delta_i}{k}
$$
where $\Delta_i\$ is the number of majority-class neighbors.

2. Normalize the difficulty ratios to obtain a sampling distribution:
$$
\hat{r}_i = \frac{r_i}{\sum_{j=1}^{N_{\text{min}}} r_j}
$$

3. Determine the number of synthetic samples to generate for \(x_i\):
$$
g_i = \hat{r}_i \cdot G
$$
where \(G\) is the total number of synthetic samples to be generated.

4. For each synthetic sample, select a minority-class neighbor \(x_{nn}\) and draw
$$
\lambda \sim \mathcal{U}(0,1)
$$

5. Generate a synthetic point:
$$
x_{\text{new}} = x_i + \lambda \left( x_{nn} - x_i \right)
$$

As introduced by He et al. (2008).



    
![png](ML2_Assignment2_files/ML2_Assignment2_40_0.png)
    


### Tomek Links

Given two samples
$$
x_i, x_j \in \mathbb{R}^d, \quad i \neq j
$$

with class labels
$$
y_i \neq y_j,
$$

the pair $(x_i, x_j)$ forms a **Tomek link** if:

1. $x_j$ is the nearest neighbor of $x_i$:
$$
d(x_i, x_j) < \min_{k \neq i} d(x_i, x_k)
$$

2. $x_i$ is the nearest neighbor of $x_j$:
$$
d(x_i, x_j) < \min_{k \neq j} d(x_j, x_k)
$$

where $d(\cdot,\cdot)$ is a distance metric (typically Euclidean).

If both conditions hold, then $(x_i, x_j)$ is a Tomek link, and the majority-class sample in the pair is usually removed, as originally proposed by Tomek (1976).

### Tomek Link Undersampling
Description from the documentation:
"TomekLinks detects and removes Tomek’s links. The underlying idea is that Tomek’s links are noisy or hard to classify observations and would not help the algorithm find a suitable discrimination boundary. (scikit-learn-contrib, n.d.)"


    
![png](ML2_Assignment2_files/ML2_Assignment2_44_0.png)
    


### SMOTETomek
Description from the documentation:    
"Over-sampling using SMOTE and cleaning using Tomek links. (scikit-learn-contrib, n.d.)"


    
![png](ML2_Assignment2_files/ML2_Assignment2_47_0.png)
    


## Training
The function below is used so the training pipeline is crash-safe with results that are persistent for evaluation outside of a single kernel's session. The model state, dataset used, and runtime are saved in a JSON manifest. This allows for convenient additions to the list of models or datasets to compare.

    [Parallel(n_jobs=-1)]: Using backend LokyBackend with 12 concurrent workers.


    [Parallel(n_jobs=-1)]: Done   1 tasks      | elapsed:    2.1s
    [Parallel(n_jobs=-1)]: Done   8 tasks      | elapsed:    2.9s
    [Parallel(n_jobs=-1)]: Done  17 tasks      | elapsed:    9.7s
    [Parallel(n_jobs=-1)]: Done  24 out of  42 | elapsed:   18.4s remaining:   13.8s
    [Parallel(n_jobs=-1)]: Done  29 out of  42 | elapsed:   23.5s remaining:   10.5s
    [Parallel(n_jobs=-1)]: Done  34 out of  42 | elapsed:   45.4s remaining:   10.7s
    [Parallel(n_jobs=-1)]: Done  39 out of  42 | elapsed:  2.7min remaining:   12.4s
    [Parallel(n_jobs=-1)]: Done  42 out of  42 | elapsed:  4.2min finished


    Saved 42 models
    Manifest updated at: saved_models/dataset_1__manifest.json


    [Parallel(n_jobs=-1)]: Using backend LokyBackend with 12 concurrent workers.
    [Parallel(n_jobs=-1)]: Done   1 tasks      | elapsed:    3.3s
    [Parallel(n_jobs=-1)]: Done   8 tasks      | elapsed:    3.6s
    [Parallel(n_jobs=-1)]: Done  17 tasks      | elapsed:    4.8s
    [Parallel(n_jobs=-1)]: Done  24 out of  42 | elapsed:    5.2s remaining:    3.9s
    [Parallel(n_jobs=-1)]: Done  29 out of  42 | elapsed:    5.9s remaining:    2.7s
    [Parallel(n_jobs=-1)]: Done  34 out of  42 | elapsed:    7.0s remaining:    1.6s
    [Parallel(n_jobs=-1)]: Done  39 out of  42 | elapsed:  4.8min remaining:   22.2s
    [Parallel(n_jobs=-1)]: Done  42 out of  42 | elapsed:  4.8min finished


## Results

### Summary
Across models and resampling variants, the results show clear trade-offs between minority‐class recall and overall precision/F1, with ensemble methods performing most consistently. RandomForest and XGBoost trained with oversampling methods (ROS/SMOTE/ADASYN) achieve the strongest balance, with high recall (~0.84–0.87), high F1 (~0.84–0.89), and excellent ROC-AUC/AUPRC (>0.97 and >0.85), indicating robust discrimination under class imbalance. In contrast, under-sampling (RUS) often boosts recall above 0.90 but collapses F1 to near zero for several models, suggesting many false positives and severe loss of precision. Baseline “raw” training generally yields strong accuracy but lower recall for linear models (SVM/LogReg), reflecting bias toward the majority class. Overall, oversampling combined with tree-based ensembles provides the most reliable performance for imbalanced classification in this dataset.




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>model</th>
      <th>train_variant</th>
      <th>accuracy</th>
      <th>recall</th>
      <th>f1</th>
      <th>pred_time_s</th>
      <th>roc_auc</th>
      <th>auprc</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>DecisionTree</td>
      <td>raw</td>
      <td>0.999122</td>
      <td>0.801047</td>
      <td>0.753695</td>
      <td>0.055726</td>
      <td>0.900251</td>
      <td>0.570381</td>
    </tr>
    <tr>
      <th>1</th>
      <td>DecisionTree</td>
      <td>ros</td>
      <td>0.999070</td>
      <td>0.743455</td>
      <td>0.728205</td>
      <td>0.034585</td>
      <td>0.871477</td>
      <td>0.530936</td>
    </tr>
    <tr>
      <th>2</th>
      <td>DecisionTree</td>
      <td>rus</td>
      <td>0.856394</td>
      <td>0.905759</td>
      <td>0.020711</td>
      <td>0.027688</td>
      <td>0.881035</td>
      <td>0.009646</td>
    </tr>
    <tr>
      <th>3</th>
      <td>DecisionTree</td>
      <td>smote</td>
      <td>0.997419</td>
      <td>0.790576</td>
      <td>0.506711</td>
      <td>0.024459</td>
      <td>0.894171</td>
      <td>0.295109</td>
    </tr>
    <tr>
      <th>4</th>
      <td>DecisionTree</td>
      <td>adasyn</td>
      <td>0.997753</td>
      <td>0.774869</td>
      <td>0.536232</td>
      <td>0.035351</td>
      <td>0.886498</td>
      <td>0.318052</td>
    </tr>
    <tr>
      <th>5</th>
      <td>DecisionTree</td>
      <td>tomek</td>
      <td>0.999113</td>
      <td>0.790576</td>
      <td>0.749380</td>
      <td>0.039006</td>
      <td>0.895020</td>
      <td>0.563450</td>
    </tr>
    <tr>
      <th>6</th>
      <td>DecisionTree</td>
      <td>smotetomek</td>
      <td>0.997419</td>
      <td>0.790576</td>
      <td>0.506711</td>
      <td>0.030671</td>
      <td>0.894171</td>
      <td>0.295109</td>
    </tr>
    <tr>
      <th>7</th>
      <td>KNN</td>
      <td>raw</td>
      <td>0.999377</td>
      <td>0.727749</td>
      <td>0.796562</td>
      <td>79.570197</td>
      <td>0.934385</td>
      <td>0.788518</td>
    </tr>
    <tr>
      <th>8</th>
      <td>KNN</td>
      <td>ros</td>
      <td>0.998955</td>
      <td>0.869110</td>
      <td>0.736142</td>
      <td>155.627114</td>
      <td>0.934360</td>
      <td>0.740791</td>
    </tr>
    <tr>
      <th>9</th>
      <td>KNN</td>
      <td>rus</td>
      <td>0.974781</td>
      <td>0.895288</td>
      <td>0.106376</td>
      <td>0.803040</td>
      <td>0.964269</td>
      <td>0.223619</td>
    </tr>
    <tr>
      <th>10</th>
      <td>KNN</td>
      <td>smote</td>
      <td>0.998025</td>
      <td>0.884817</td>
      <td>0.600355</td>
      <td>154.172345</td>
      <td>0.947162</td>
      <td>0.619238</td>
    </tr>
    <tr>
      <th>11</th>
      <td>KNN</td>
      <td>adasyn</td>
      <td>0.998016</td>
      <td>0.884817</td>
      <td>0.599291</td>
      <td>152.576721</td>
      <td>0.947155</td>
      <td>0.614612</td>
    </tr>
    <tr>
      <th>12</th>
      <td>KNN</td>
      <td>tomek</td>
      <td>0.999359</td>
      <td>0.727749</td>
      <td>0.792023</td>
      <td>78.124121</td>
      <td>0.934379</td>
      <td>0.783644</td>
    </tr>
    <tr>
      <th>13</th>
      <td>KNN</td>
      <td>smotetomek</td>
      <td>0.998025</td>
      <td>0.884817</td>
      <td>0.600355</td>
      <td>153.992014</td>
      <td>0.947162</td>
      <td>0.619238</td>
    </tr>
    <tr>
      <th>14</th>
      <td>LogReg</td>
      <td>raw</td>
      <td>0.999210</td>
      <td>0.607330</td>
      <td>0.720497</td>
      <td>0.026886</td>
      <td>0.978590</td>
      <td>0.778685</td>
    </tr>
    <tr>
      <th>15</th>
      <td>LogReg</td>
      <td>ros</td>
      <td>0.976598</td>
      <td>0.910995</td>
      <td>0.115461</td>
      <td>0.028231</td>
      <td>0.982551</td>
      <td>0.754136</td>
    </tr>
    <tr>
      <th>16</th>
      <td>LogReg</td>
      <td>rus</td>
      <td>0.949580</td>
      <td>0.926702</td>
      <td>0.058052</td>
      <td>0.020716</td>
      <td>0.979839</td>
      <td>0.705627</td>
    </tr>
    <tr>
      <th>17</th>
      <td>LogReg</td>
      <td>smote</td>
      <td>0.974439</td>
      <td>0.916230</td>
      <td>0.107296</td>
      <td>0.010672</td>
      <td>0.980447</td>
      <td>0.759848</td>
    </tr>
    <tr>
      <th>18</th>
      <td>LogReg</td>
      <td>adasyn</td>
      <td>0.923220</td>
      <td>0.942408</td>
      <td>0.039530</td>
      <td>0.013771</td>
      <td>0.979738</td>
      <td>0.746587</td>
    </tr>
    <tr>
      <th>19</th>
      <td>LogReg</td>
      <td>tomek</td>
      <td>0.999228</td>
      <td>0.617801</td>
      <td>0.728395</td>
      <td>0.020064</td>
      <td>0.978302</td>
      <td>0.779355</td>
    </tr>
    <tr>
      <th>20</th>
      <td>LogReg</td>
      <td>smotetomek</td>
      <td>0.974439</td>
      <td>0.916230</td>
      <td>0.107296</td>
      <td>0.013776</td>
      <td>0.980447</td>
      <td>0.759848</td>
    </tr>
    <tr>
      <th>21</th>
      <td>RandomForest</td>
      <td>raw</td>
      <td>0.999535</td>
      <td>0.790576</td>
      <td>0.850704</td>
      <td>0.986634</td>
      <td>0.956408</td>
      <td>0.845224</td>
    </tr>
    <tr>
      <th>22</th>
      <td>RandomForest</td>
      <td>ros</td>
      <td>0.999579</td>
      <td>0.790576</td>
      <td>0.862857</td>
      <td>0.859913</td>
      <td>0.956483</td>
      <td>0.861788</td>
    </tr>
    <tr>
      <th>23</th>
      <td>RandomForest</td>
      <td>rus</td>
      <td>0.957612</td>
      <td>0.910995</td>
      <td>0.067220</td>
      <td>0.694043</td>
      <td>0.978778</td>
      <td>0.732658</td>
    </tr>
    <tr>
      <th>24</th>
      <td>RandomForest</td>
      <td>smote</td>
      <td>0.999482</td>
      <td>0.842932</td>
      <td>0.845144</td>
      <td>1.208716</td>
      <td>0.981222</td>
      <td>0.852379</td>
    </tr>
    <tr>
      <th>25</th>
      <td>RandomForest</td>
      <td>adasyn</td>
      <td>0.999456</td>
      <td>0.837696</td>
      <td>0.837696</td>
      <td>1.338153</td>
      <td>0.975739</td>
      <td>0.855059</td>
    </tr>
    <tr>
      <th>26</th>
      <td>RandomForest</td>
      <td>tomek</td>
      <td>0.999491</td>
      <td>0.785340</td>
      <td>0.837989</td>
      <td>0.958885</td>
      <td>0.954065</td>
      <td>0.846160</td>
    </tr>
    <tr>
      <th>27</th>
      <td>RandomForest</td>
      <td>smotetomek</td>
      <td>0.999482</td>
      <td>0.842932</td>
      <td>0.845144</td>
      <td>0.890822</td>
      <td>0.981222</td>
      <td>0.852379</td>
    </tr>
    <tr>
      <th>28</th>
      <td>SVM</td>
      <td>raw</td>
      <td>0.999184</td>
      <td>0.586387</td>
      <td>0.706625</td>
      <td>0.014556</td>
      <td>0.968044</td>
      <td>0.788889</td>
    </tr>
    <tr>
      <th>29</th>
      <td>SVM</td>
      <td>ros</td>
      <td>0.981303</td>
      <td>0.910995</td>
      <td>0.140436</td>
      <td>0.013436</td>
      <td>0.983547</td>
      <td>0.763651</td>
    </tr>
    <tr>
      <th>30</th>
      <td>SVM</td>
      <td>rus</td>
      <td>0.944506</td>
      <td>0.931937</td>
      <td>0.053309</td>
      <td>0.019752</td>
      <td>0.978143</td>
      <td>0.759008</td>
    </tr>
    <tr>
      <th>31</th>
      <td>SVM</td>
      <td>smote</td>
      <td>0.978248</td>
      <td>0.905759</td>
      <td>0.122521</td>
      <td>0.011363</td>
      <td>0.981545</td>
      <td>0.755012</td>
    </tr>
    <tr>
      <th>32</th>
      <td>SVM</td>
      <td>adasyn</td>
      <td>0.932446</td>
      <td>0.931937</td>
      <td>0.044213</td>
      <td>0.008300</td>
      <td>0.980581</td>
      <td>0.763540</td>
    </tr>
    <tr>
      <th>33</th>
      <td>SVM</td>
      <td>tomek</td>
      <td>0.999184</td>
      <td>0.586387</td>
      <td>0.706625</td>
      <td>0.021884</td>
      <td>0.968360</td>
      <td>0.788805</td>
    </tr>
    <tr>
      <th>34</th>
      <td>SVM</td>
      <td>smotetomek</td>
      <td>0.978248</td>
      <td>0.905759</td>
      <td>0.122521</td>
      <td>0.016837</td>
      <td>0.981545</td>
      <td>0.755012</td>
    </tr>
    <tr>
      <th>35</th>
      <td>XGBoost</td>
      <td>raw</td>
      <td>0.997165</td>
      <td>0.036649</td>
      <td>0.041543</td>
      <td>0.255129</td>
      <td>0.522292</td>
      <td>0.004133</td>
    </tr>
    <tr>
      <th>36</th>
      <td>XGBoost</td>
      <td>ros</td>
      <td>0.999658</td>
      <td>0.848168</td>
      <td>0.892562</td>
      <td>0.290471</td>
      <td>0.977683</td>
      <td>0.874546</td>
    </tr>
    <tr>
      <th>37</th>
      <td>XGBoost</td>
      <td>rus</td>
      <td>0.936878</td>
      <td>0.916230</td>
      <td>0.046413</td>
      <td>0.155677</td>
      <td>0.975615</td>
      <td>0.616196</td>
    </tr>
    <tr>
      <th>38</th>
      <td>XGBoost</td>
      <td>smote</td>
      <td>0.999149</td>
      <td>0.869110</td>
      <td>0.773893</td>
      <td>0.350550</td>
      <td>0.973757</td>
      <td>0.865412</td>
    </tr>
    <tr>
      <th>39</th>
      <td>XGBoost</td>
      <td>adasyn</td>
      <td>0.999096</td>
      <td>0.869110</td>
      <td>0.763218</td>
      <td>0.413352</td>
      <td>0.976470</td>
      <td>0.851616</td>
    </tr>
    <tr>
      <th>40</th>
      <td>XGBoost</td>
      <td>tomek</td>
      <td>0.999166</td>
      <td>0.727749</td>
      <td>0.745308</td>
      <td>0.307454</td>
      <td>0.865835</td>
      <td>0.726437</td>
    </tr>
    <tr>
      <th>41</th>
      <td>XGBoost</td>
      <td>smotetomek</td>
      <td>0.999149</td>
      <td>0.869110</td>
      <td>0.773893</td>
      <td>0.308285</td>
      <td>0.973757</td>
      <td>0.865412</td>
    </tr>
  </tbody>
</table>
</div>



### Recall
The recall plots show that resampling generally increases minority-class detection across most models, with ROS, SMOTE, and ADASYN producing consistently high recall values. Under-sampling (RUS) often yields the highest recall, especially for linear models and XGBoost, but this can come at the cost of precision as seen in the earlier metric table. Notably, XGBoost performs very poorly without resampling (raw), highlighting how strongly this dataset’s imbalance affects certain classifiers.


    
![png](ML2_Assignment2_files/ML2_Assignment2_60_0.png)
    


### Receiver Operating Characteristic (ROC) Curves

The ROC curves show that most models achieve strong class separation across resampling variants, with AUC values typically above 0.90, indicating good discrimination despite imbalance. Logistic Regression, SVM, and RandomForest remain consistently high across all variants, suggesting these models are relatively stable to the choice of resampling. In contrast, XGBoost performs poorly on the raw data (AUC ≈ 0.52) but improves dramatically with oversampling methods like ROS and SMOTE (AUC ≈ 0.97–0.98), highlighting the importance of resampling for boosting-based learners in imbalanced settings.


    
![png](ML2_Assignment2_files/ML2_Assignment2_62_0.png)
    


### Precision-Recall Curves

The Precision–Recall curves highlight larger differences between resampling strategies than the ROC curves, making them more informative for this imbalanced problem. RandomForest and XGBoost with oversampling (ROS/SMOTE/ADASYN) achieve the highest average precision (AP ≈ 0.85–0.87), showing strong precision even at high recall levels. In contrast, raw XGBoost collapses completely (AP ≈ 0.004) and RUS variants often reduce precision substantially, confirming that aggressive under-sampling can harm positive-class reliability despite high recall.



    
![png](ML2_Assignment2_files/ML2_Assignment2_64_0.png)
    


### Area Under Precision-Recall Curves (AUPRC)

These plots summarize the best-performing resampling strategy for each model based on AUPRC, showing that ensemble methods benefit most from oversampling. RandomForest and XGBoost achieve the strongest Precision–Recall performance with ROS, reaching the highest AP values (~0.86–0.88), indicating reliable minority-class prediction. In contrast, simpler models such as DecisionTree, KNN, SVM, and LogReg perform best under minimal or cleaning-based resampling (raw/tomek), suggesting their baseline decision boundaries are less sensitive to synthetic oversampling.


    
![png](ML2_Assignment2_files/ML2_Assignment2_67_0.png)
    


### Best Results for each model

Overall, the summary results show that the optimal resampling strategy depends strongly on the model type. Ensemble classifiers benefit the most from oversampling: XGBoost with ROS achieves the best minority-class performance (AUPRC ≈ 0.875), closely followed by RandomForest with ROS (AUPRC ≈ 0.862), confirming that synthetic balancing improves their ability to detect rare positives. In contrast, simpler classifiers such as DecisionTree, KNN, and SVM perform best under the raw data distribution, indicating that additional resampling provides limited improvement and may introduce noise for these methods.




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>model</th>
      <th>train_variant</th>
      <th>auprc</th>
      <th>roc_auc</th>
      <th>path</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>DecisionTree</td>
      <td>raw</td>
      <td>0.570381</td>
      <td>0.900251</td>
      <td>saved_models/dataset_1__raw__DecisionTree.joblib</td>
    </tr>
    <tr>
      <th>1</th>
      <td>KNN</td>
      <td>raw</td>
      <td>0.788518</td>
      <td>0.934385</td>
      <td>saved_models/dataset_1__raw__KNN.joblib</td>
    </tr>
    <tr>
      <th>2</th>
      <td>LogReg</td>
      <td>tomek</td>
      <td>0.779355</td>
      <td>0.978302</td>
      <td>saved_models/dataset_1__tomek__LogReg.joblib</td>
    </tr>
    <tr>
      <th>3</th>
      <td>RandomForest</td>
      <td>ros</td>
      <td>0.861788</td>
      <td>0.956483</td>
      <td>saved_models/dataset_1__ros__RandomForest.joblib</td>
    </tr>
    <tr>
      <th>4</th>
      <td>SVM</td>
      <td>raw</td>
      <td>0.788889</td>
      <td>0.968044</td>
      <td>saved_models/dataset_1__raw__SVM.joblib</td>
    </tr>
    <tr>
      <th>5</th>
      <td>XGBoost</td>
      <td>ros</td>
      <td>0.874546</td>
      <td>0.977683</td>
      <td>saved_models/dataset_1__ros__XGBoost.joblib</td>
    </tr>
  </tbody>
</table>
</div>



## Conclusion

This study demonstrates that addressing class imbalance through resampling has a significant impact on model performance, particularly when evaluating minority-class detection. Across all experiments, ensemble-based methods such as RandomForest and XGBoost achieved the strongest and most consistent results when paired with oversampling approaches like ROS and SMOTE, producing the highest AUPRC and ROC-AUC scores. In contrast, under-sampling methods such as RUS often increased recall but severely reduced precision and F1, making them less reliable for practical use. Simpler models including DecisionTree, KNN, and SVM showed limited improvement from resampling and in several cases performed best on the raw dataset, suggesting reduced sensitivity to synthetic balancing. Overall, the results confirm that oversampling combined with robust ensemble classifiers provides the most effective solution for imbalanced classification tasks, emphasizing the importance of selecting resampling strategies tailored to the chosen model.

## Resources

Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). SMOTE: Synthetic minority over-sampling technique. Journal of Artificial Intelligence Research, 16, 321–357. https://doi.org/10.1613/jair.953

He, H., Bai, Y., Garcia, E. A., & Li, S. (2008). ADASYN: Adaptive synthetic sampling approach for imbalanced learning. In *Proceedings of the IEEE International Joint Conference on Neural Networks* (pp. 1322–1328). https://doi.org/10.1109/IJCNN.2008.4633969

Monterola, C. (2025). *Week 4 lecture notes on Machine Learning 2* [Lecture notes]. COSCI222_0.MSDS-2026.03, Asian Institute of Management.

Machine Learning Group – ULB. (n.d.). *Credit card fraud detection* [Data set]. Kaggle. Retrieved February 2, 2026, from https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

scikit-learn-contrib. (n.d.). Over-sampling methods. imbalanced-learn. Retrieved February 1, 2026, from https://imbalanced-learn.org/stable/references/over_sampling.html

scikit-learn-contrib. (n.d.). Under-sampling methods. imbalanced-learn. Retrieved February 1, 2026, from https://imbalanced-learn.org/stable/references/under_sampling.html

scikit-learn-contrib. (n.d.). Combine: Over- and under-sampling methods. imbalanced-learn. Retrieved February 1, 2026, from https://imbalanced-learn.org/stable/references/combine.html

scikit-learn developers. (n.d.). *MinMaxScaler*. scikit-learn documentation. Retrieved February 2, 2026, from https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.MinMaxScaler.html

Tomek, I. (1976). Two modifications of CNN. IEEE Transactions on Systems, Man, and Cybernetics, 6(11), 769–772.
