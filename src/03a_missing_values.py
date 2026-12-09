# Missing values in the training data (2018-2023).
# Makes results/missing_audit.csv and figures/fig_missing_values.png.
# Run from src/: python 03_missing_values.py

import numpy as np
import matplotlib.pyplot as plt

from missing_value_tools import read_split, missing_audit

train = read_split('../data/hmda_train.csv')
print(train.shape)
print('denial rate:', round(train['denied'].mean(), 4))

# How many rows are missing in each feature, and the denial rate with and without the value.
audit = missing_audit(train)
print(audit.to_string())
audit.to_csv('../results/missing_audit.csv', index=False)

# DTI: NA and Exempt are kept as two categories because their denial rates differ.
for code in ['NA', 'Exempt']:
    rows = train['debt_to_income_ratio'] == code
    print(code, rows.sum(), 'rows, denial rate', round(train.loc[rows, 'denied'].mean(), 3))

# Figure: left = % missing, right = denial rate with and without the value.
show = audit.iloc[::-1].reset_index(drop=True)
y_pos = np.arange(len(show))

fig, axes = plt.subplots(1, 2, figsize=(13, 7), sharey=True)

axes[0].barh(y_pos, show['missing_percent'], color='gray')
axes[0].set_yticks(y_pos)
axes[0].set_yticklabels(show['feature'], fontsize=13)
axes[0].set_xlabel('missing (% of training rows)', fontsize=13)
axes[0].tick_params(axis='x', labelsize=12)

axes[1].scatter(show['denial_rate_not_missing'], y_pos, color='tab:blue', s=70, label='value present')
axes[1].scatter(show['denial_rate_missing'], y_pos, color='tab:red', s=70, label='value missing')
axes[1].axvline(train['denied'].mean(), color='black', linestyle='--', linewidth=1, label='overall')
axes[1].set_xlabel('denial rate', fontsize=13)
axes[1].tick_params(axis='x', labelsize=12)
axes[1].legend(fontsize=12, loc='lower right')

fig.suptitle('Missing values in the training data (2018-2023)', fontsize=15)
plt.tight_layout()
plt.savefig('../figures/fig_missing_values.png', dpi=300)
