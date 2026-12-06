import pandas as pd
import numpy as np
from pathlib import Path
from IPython.display import display
app = pd.read_csv('/content/drive/MyDrive/Consumer_Lending_Risk_Analysis/data/raw/credit_risk_applicants.csv')
prev = pd.read_csv('/content/drive/MyDrive/Consumer_Lending_Risk_Analysis/data/raw/credit_risk_previous_loans.csv')
meta = pd.read_csv('/content/drive/MyDrive/Consumer_Lending_Risk_Analysis/data/raw/credit_risk_metadata.csv', encoding='cp1252')
def missing(df):
    result = pd.DataFrame({'Missing_Count':df.isna().sum(), 'Missing_Percentage':df.isna().mean()*100})
    return result[result.Missing_Count > 0].sort_values('Missing_Count', ascending=False)
print('Raw shapes:', app.shape, prev.shape, meta.shape)
print('Duplicate rows:', app.duplicated().sum(), prev.duplicated().sum())
print('Duplicate IDs:', app.SK_ID_CURR.duplicated().sum(), prev.SK_ID_PREV.duplicated().sum())
display(app.head(), prev.head(), meta.head())
app.info(); prev.info()
display(app.describe().T, prev.describe().T, app.TARGET.value_counts())
app_missing = missing(app); prev_missing = missing(prev)
display(app_missing, prev_missing)
keep = ['EXT_SOURCE_1','OWN_CAR_AGE','YEARS_BUILD_AVG','APARTMENTS_AVG','LIVINGAREA_AVG','HOUSETYPE_MODE']
app_drop = [c for c in app_missing.index[app_missing.Missing_Percentage > 50] if c not in keep]
prev_drop = ['RATE_INTEREST_PRIVILEGED','RATE_INTEREST_PRIMARY']
app = app.drop(columns=app_drop); prev = prev.drop(columns=prev_drop)
print('Dropped:', app_drop, prev_drop)
for c in ['HOUSETYPE_MODE','EMERGENCYSTATE_MODE','OCCUPATION_TYPE','NAME_TYPE_SUITE']:
    app[c] = app[c].fillna('Unknown')
for c in ['NAME_TYPE_SUITE','PRODUCT_COMBINATION']:
    prev[c] = prev[c].fillna('Unknown')
for c in ['AMT_GOODS_PRICE','AMT_ANNUITY','DAYS_LAST_PHONE_CHANGE']:
    app[c] = app[c].fillna(app[c].median())
app['CNT_FAM_MEMBERS'] = app.CNT_FAM_MEMBERS.fillna(app.CNT_FAM_MEMBERS.mode()[0])
owner = app.FLAG_OWN_CAR.eq('Y')
app.loc[owner,'OWN_CAR_AGE'] = app.loc[owner,'OWN_CAR_AGE'].fillna(app.loc[owner,'OWN_CAR_AGE'].median())
app['DAYS_EMPLOYED_ANOMALY'] = app.DAYS_EMPLOYED.eq(365243).astype(int)
print('Employment anomalies:', app.DAYS_EMPLOYED_ANOMALY.sum())
app['DAYS_EMPLOYED'] = app.DAYS_EMPLOYED.replace(365243,np.nan)
for c in ['DAYS_FIRST_DRAWING','DAYS_FIRST_DUE','DAYS_LAST_DUE_1ST_VERSION','DAYS_LAST_DUE','DAYS_TERMINATION']:
    print(c, prev[c].eq(365243).sum())
    prev[c] = prev[c].replace(365243,np.nan)
bureau = [c for c in app if c.startswith('AMT_REQ_CREDIT_BUREAU_')]
social = ['OBS_30_CNT_SOCIAL_CIRCLE','OBS_60_CNT_SOCIAL_CIRCLE','DEF_30_CNT_SOCIAL_CIRCLE','DEF_60_CNT_SOCIAL_CIRCLE']
app['CREDIT_BUREAU_MISSING'] = app[bureau].isna().any(axis=1).astype(int)
app['SOCIAL_CIRCLE_MISSING'] = app[social].isna().any(axis=1).astype(int)
print('Previous missing by status (%)')
display(prev.groupby('NAME_CONTRACT_STATUS')[['AMT_DOWN_PAYMENT','AMT_ANNUITY','CNT_PAYMENT']].agg(lambda x:x.isna().mean()*100))
print('Previous down payment missing by contract type (%)')
display(prev.groupby('NAME_CONTRACT_TYPE').AMT_DOWN_PAYMENT.agg(lambda x:x.isna().mean()*100))
app_missing_final = missing(app); prev_missing_final = missing(prev)
display(app_missing_final, prev_missing_final)
outlier_cols = ['AMT_INCOME_TOTAL','AMT_CREDIT','AMT_ANNUITY','AMT_GOODS_PRICE','OWN_CAR_AGE','DAYS_EMPLOYED','CNT_CHILDREN','CNT_FAM_MEMBERS']
rows=[]
for c in outlier_cols:
    q1,q3=app[c].quantile([.25,.75]); iqr=q3-q1
    lo,hi=q1-1.5*iqr,q3+1.5*iqr
    count=((app[c]<lo)|(app[c]>hi)).sum()
    rows.append([c,q1,q3,iqr,lo,hi,count,100*count/app[c].count()])
outlier_summary=pd.DataFrame(rows,columns=['Column','Q1','Q3','IQR','Lower_Bound','Upper_Bound','Outlier_Count','Outlier_Percentage'])
display(outlier_summary)
app['INCOME_OUTLIER'] = (app.AMT_INCOME_TOTAL > 337500).astype(int)
app['CAR_AGE_OUTLIER'] = (app.OWN_CAR_AGE > 30).astype(int)
print('Flag counts:',app.INCOME_OUTLIER.sum(),app.CAR_AGE_OUTLIER.sum())
print('Cleaned shapes:',app.shape,prev.shape)
Path('/content/drive/MyDrive/Consumer_Lending_Risk_Analysis/data/cleaned').mkdir(parents=True,exist_ok=True)
app.to_csv('/content/drive/MyDrive/Consumer_Lending_Risk_Analysis/data/cleaned/applicants_cleaned.csv',index=False)
prev.to_csv('/content/drive/MyDrive/Consumer_Lending_Risk_Analysis/data/cleaned/previous_loans_cleaned.csv',index=False)
