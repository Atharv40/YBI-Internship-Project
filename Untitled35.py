#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd


# In[3]:


admission = pd.read_csv('https://github.com/ybifoundation/Dataset/raw/main/Admission%20Chance.csv')


# In[5]:


admission.head()


# In[7]:


admission.info()


# In[9]:


admission.describe()


# In[11]:


admission.columns


# In[13]:


y = admission['Chance of Admit ']


# In[15]:


X = admission.drop(['Serial No','Chance of Admit '],axis=1)


# In[17]:


from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X,y, train_size=0.7, random_state=2529)


# In[19]:


X_train.shape, X_test.shape, y_train.shape, y_test.shape


# In[21]:


from sklearn.linear_model import LinearRegression
model = LinearRegression()


# In[23]:


model.fit(X_train,y_train)


# In[25]:


model.intercept_


# In[27]:


model.coef_


# In[29]:


y_pred = model.predict(X_test)


# In[31]:


y_pred


# In[33]:


from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error
     


# In[35]:


mean_absolute_error(y_test,y_pred)


# In[37]:


mean_absolute_percentage_error(y_test,y_pred)


# In[39]:


mean_squared_error(y_test,y_pred)


# In[ ]:




