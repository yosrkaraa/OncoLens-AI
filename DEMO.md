# Professor demonstration · five minutes

1. **Home and Project** · Introduce three separate questions. Which WDBC label does the ANN predict? Which morphology group is nearest? How unusual are the measurements? Emphasize academic use.
2. **Dataset** · Show the 569 rows, 357 benign and 212 malignant labels, and 30 numerical inputs. Select radius_mean and hover over its correlation with perimeter_mean. Explain why correlated size measures can share attribution.
3. **Training** · Show saved versions. For a live run click Retrain BO2 and observe logs and elapsed time. Allow several minutes for Train All Models if demonstrating the full search. Describe how the held-out data stays out of tuning.
4. **New Analysis** · Click Load Real Dataset Example once on a fresh form. Check ID 865137. Review mean, standard error and worst values, then Run All Models. The notebook’s first held-out row is classified benign. The estimated malignant probability is below 0.01%.
5. **Tumor segmentation** · Show cluster 0. The distances are about 3.328 and 7.856. Explain why the smaller distance wins. The PCA plot is a projection. There is no staging information.
6. **Anomaly detection** · Compare 1.05854 against 1.43093. This row is below the threshold. A high score indicates unusual measurements and cannot establish malignancy.
7. **Explainable AI** · Switch from Global to Local. Point out that texture_mean lowers this probability relative to sampled backgrounds. Explain that ridge fidelity is modest here (weighted R² about 0.312). Avoid relying on the surrogate alone. Shapley effects reconstruct the output when all 30 are added to the baseline.
8. **Evaluation** · Compare the article-inspired ANN and final candidate in the ROC selector. Discuss two missed malignant cases among 42, the modest held-out silhouette of 0.3174 and the synthetic proxy AUC of 0.9385. These measure different tasks.

If asked why the more separated hierarchical solution was not deployed, compare training stability ARI (about 0.246 versus 0.933 for K-means) and the need to assign new rows directly. If asked whether feature selection reduced complexity, explain that the winning selector retained every engineered and original feature.


## Optional What-if demonstration

Open What-if and choose held-out ID 84667401. Select texture_mean and change 22.61 to 30. With the supplied ANN, estimated malignant probability moves from 56.38% to 99.33%. Compare the two bars and point out that the predicted label stays malignant. Inspect changes in local Shapley contributions, switch to anomaly explanations and reset. This example was chosen near the classifier decision boundary to illustrate sensitivity. It is a hypothetical input edit and says nothing about how a person's health will change.
