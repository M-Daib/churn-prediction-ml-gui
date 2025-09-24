import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set multiple color palettes for variation
palettes = [
    ["#000000", "#0000FF"],  # Black + Blue
    ["#8e44ad", "#f1c40f"],  # Purple + yellow
    ["#1abc9c", "#34495e"],  # Teal + navy
    ["#d35400", "#7f8c8d"],  # Orange + grey
    ["#c0392b", "#27ae60"],  # Red + green
    ["#2980b9", "#f39c12"]   # Blue + orange
]
sns.set_style("whitegrid")

# Load the data
df = pd.read_csv('C:/Users/abdo4/Desktop/project data/WA_Fn-UseC_-Telco-Customer-Churn.csv')
# Preprocessing
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
df['TotalCharges'] = df['TotalCharges'].fillna(0)
df['SeniorCitizen'] = df['SeniorCitizen'].map({0: 'No', 1: 'Yes'})
df['TenureGroup'] = pd.cut(df['tenure'], bins=[0, 12, 24, 36, 48, 60, 72],
                           labels=['0-12', '13-24', '25-36', '37-48', '49-60', '61-72'])
df['MonthlyChargesGroup'] = pd.cut(df['MonthlyCharges'], bins=[0, 30, 60, 90, 120],
                                   labels=['0-30', '31-60', '61-90', '91-120'])
df['TotalChargesGroup'] = pd.cut(df['TotalCharges'], bins=[0, 1000, 2000, 3000, 4000, 5000, 10000],
                                 labels=['0-1k', '1-2k', '2-3k', '3-4k', '4-5k', '5k+'])

# Plot 1: Pie Chart
plt.figure(figsize=(8, 6))
df['Churn'].value_counts().plot.pie(autopct='%1.1f%%', 
                                    colors=palettes[0], labels=['No Churn', 'Churn'])
plt.title('Overall Customer Churn Distribution')
plt.ylabel('')
plt.tight_layout()
plt.show()

# Plot 2: Demographics
plt.figure(figsize=(15, 10))
sns.set_palette(palettes[1])

plt.subplot(2, 2, 1)
sns.countplot(x='gender', hue='Churn', data=df)
plt.title('Churn by Gender')

plt.subplot(2, 2, 2)
sns.countplot(x='SeniorCitizen', hue='Churn', data=df)
plt.title('Churn by Senior Citizen')

sns.set_palette(palettes[2])
plt.subplot(2, 2, 3)
sns.countplot(x='Partner', hue='Churn', data=df)
plt.title('Churn by Partner')

plt.subplot(2, 2, 4)
sns.countplot(x='Dependents', hue='Churn', data=df)
plt.title('Churn by Dependents')
plt.tight_layout()
plt.show()

# Plot 3: Services
services = ['PhoneService', 'MultipleLines', 'InternetService', 
            'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 
            'TechSupport', 'StreamingTV', 'StreamingMovies']

plt.figure(figsize=(15, 20))
for i, service in enumerate(services, 1):
    sns.set_palette(palettes[i % len(palettes)])
    plt.subplot(5, 2, i)
    sns.countplot(x=service, hue='Churn', data=df)
    plt.title(f'Churn by {service}')
    plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Plot 4: Contract & Payment
plt.figure(figsize=(15, 5))
sns.set_palette(palettes[3])
plt.subplot(1, 2, 1)
sns.countplot(x='Contract', hue='Churn', data=df, order=['Month-to-month', 'One year', 'Two year'])
plt.title('Churn by Contract')

sns.set_palette(palettes[4])
plt.subplot(1, 2, 2)
sns.countplot(x='PaymentMethod', hue='Churn', data=df)
plt.title('Churn by Payment')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Plot 5: Tenure Groups
sns.set_palette(palettes[5])
plt.figure(figsize=(10, 6))
sns.countplot(x='TenureGroup', hue='Churn', data=df)
plt.title('Churn by Tenure Group')
plt.tight_layout()
plt.show()

# Plot 6: Tenure Histogram
sns.set_palette(palettes[0])
plt.figure(figsize=(10, 6))
sns.histplot(data=df, x='tenure', hue='Churn', element='step', 
             stat='density', common_norm=False, bins=24)
plt.title('Tenure Distribution by Churn')
plt.tight_layout()
plt.show()

# Plot 7: Monthly Charges Group
sns.set_palette(palettes[1])
plt.figure(figsize=(10, 6))
sns.countplot(x='MonthlyChargesGroup', hue='Churn', data=df)
plt.title('Churn by Monthly Charges Group')
plt.tight_layout()
plt.show()

# Plot 8: Monthly Charges Boxplot
sns.set_palette(palettes[2])
plt.figure(figsize=(10, 6))
sns.boxplot(x='Churn', y='MonthlyCharges', data=df)
plt.title('Monthly Charges by Churn')
plt.xticks([0, 1], ['No Churn', 'Churn'])
plt.tight_layout()
plt.show()

# Plot 9: Total Charges Group
sns.set_palette(palettes[3])
plt.figure(figsize=(10, 6))
sns.countplot(x='TotalChargesGroup', hue='Churn', data=df)
plt.title('Churn by Total Charges Group')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Plot 10: Correlation
sns.set_palette("coolwarm")
plt.figure(figsize=(8, 6))
corr = df[['tenure', 'MonthlyCharges', 'TotalCharges', 'Churn']].corr()
sns.heatmap(corr, annot=True, cmap='coolwarm', center=0)
plt.title('Correlation Heatmap')
plt.tight_layout()
plt.show()

# Plot 11: Pairplot
sns.set_palette(palettes[4])
sns.pairplot(df[['tenure', 'MonthlyCharges', 'TotalCharges', 'Churn']], 
             hue='Churn', diag_kind='kde', plot_kws={'alpha': 0.6})
plt.suptitle('Pairplot of Numerical Features', y=1.02)
plt.tight_layout()
plt.show()

# Plot 12-15: Churn Rate by Group (Stacked Bars/Line)
for name, group_col in zip(['Internet Service', 'Contract', 'Payment Method', 'Tenure'],
                           ['InternetService', 'Contract', 'PaymentMethod', 'TenureGroup']):
    plt.figure(figsize=(10, 6))
    group_data = df.groupby([group_col, 'Churn']).size().unstack()
    group_data['Total'] = group_data.sum(axis=1)
    group_data['ChurnRate'] = group_data[1] / group_data['Total'] * 100

    sns.set_palette(palettes[np.random.randint(0, len(palettes))])
    ax = group_data['ChurnRate'].sort_values(ascending=False).plot(
        kind='bar' if group_col != 'TenureGroup' else 'line',
        marker='o' if group_col == 'TenureGroup' else None,
        color='#e74c3c')

    plt.title(f'Churn Rate by {name}')
    plt.xlabel(group_col)
    plt.ylabel('Churn Rate (%)')
    plt.xticks(rotation=0 if group_col != 'PaymentMethod' else 45)

    for p in ax.patches if group_col != 'TenureGroup' else []:
        ax.annotate(f"{p.get_height():.1f}%", 
                    (p.get_x() + p.get_width() / 2., p.get_height()), 
                    ha='center', va='center', xytext=(0, 10), 
                    textcoords='offset points')

    if group_col == 'TenureGroup':
        for x, y in zip(group_data.index, group_data['ChurnRate']):
            plt.text(x, y, f"{y:.1f}%", ha='center', va='bottom')

    plt.tight_layout()
    plt.show()
