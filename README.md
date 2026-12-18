# FuncTriPep

FuncTriPep classifies bioactive peptides by function and ranks candidates for angiotensin-converting enzyme (ACE) inhibition. It combines sequence embeddings from the pretrained protein language model ESM-2 with handcrafted sequence and physicochemical features.

## How it works

FuncTriPep extracts two sets of features from each peptide sequence.

| Feature set | Dimensions | Description |
| --- | ---: | --- |
| ESM-2 embedding | 1,280 | Sequence representation learned by ESM-2 |
| Handcrafted features | 30 | Peptide length, amino acid composition, hydrophobicity, charge, polarity, aromaticity, and other properties |

The model concatenates the two feature sets into a single 1,310-dimensional vector. A LightGBM classifier then estimates the probability that the peptide belongs to each of four classes.

| Label | Peptide class |
| --- | --- |
| ACEIP | ACE-inhibitory peptides |
| ABP | Antibacterial peptides |
| ACP | Anticancer peptides |
| Negative | Background peptides |

Candidates are ranked by their predicted probability for the target class to prioritize peptides for molecular docking and experimental testing. Feature ablation experiments assess how each feature set affects classification performance, while SHAP analysis shows how individual features contribute to predictions.

## Model performance

FuncTriPep achieved **96.29% accuracy** and **96.45% balanced accuracy** across the four classes. The one-vs-rest (OvR) evaluation treated ACE-inhibitory peptides as the positive class and grouped the other three classes together.

| Metric | Four-class classification | ACEIP vs. rest |
| --- | ---: | ---: |
| Accuracy | 0.9629 | 0.9718 |
| Precision | 0.9647 | 0.9720 |
| Recall | 0.9645 | 0.9419 |
| Specificity | 0.9874 | 0.9866 |
| F1-score | 0.9642 | 0.9567 |
| Matthews correlation coefficient (MCC) | 0.9501 | 0.9361 |

Of the 323 antibacterial and anticancer peptides evaluated, FuncTriPep misclassified 5 as ACE-inhibitory peptides.

## Screening soybean peptides for ACE inhibition

Peptidomic analysis identified **1,029 nonredundant peptide sequences** in the &lt;3 kDa ultrafiltration fraction of a soybean protein hydrolysate (SPF).

The researchers ranked these sequences by their predicted ACEIP probability. They then used physicochemical properties, predicted toxicity and allergenicity, and molecular docking results to select four candidates for *in vitro* testing.

**All four candidates inhibited ACE in vitro.** Each showed a higher percentage of ACE inhibition than either of the two control peptides from the same fraction that FuncTriPep had classified as negative.
