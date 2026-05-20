#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Apr  1 14:07:22 2025

@author: yashgupta
"""

import pickle
import streamlit as st
from streamlit_option_menu import option_menu
#loading a szved model
diabetes_model=pickle.load(open("/Users/yashgupta/Desktop/multiple disease system/saved model/trained_model.sav",'rb'))


heart_disease_model=pickle.load(open("/Users/yashgupta/Desktop/multiple disease system/saved model/heart_trained_model.sav",'rb'))

#sidebaer for navigation
with st.sidebar:
    selected=option_menu('Multiple Disease Prediction System',
                         ['Diabetes Prediction',
                         'Heart Disease Prediction'],
                         icons=['activity','heart'],default_index=0)

#diabetes prediction
if selected==('Diabetes Prediction'):  
    #page title
    st.title("Diabetes Prediction using Ml")
    
    #getting input data from user
    col1,col2,col3=st.columns(3)
    with col1:
        Pregnancies=st.text_input('Number of Pregnancies')
    with col2:
        Glucose=st.text_input('Glucose level')
    with col3:
        BloodPressure=st.text_input('Blood Pressure Value')
    with col1:
        SkinThickness=st.text_input('Skin Thickness Value')
    with col2:
        Insulin=st.text_input('Insulin level')
    with col3:
        BMI=st.text_input('BMI Value')
    with col1:
        DiabetesPedigreeFunction=st.text_input('Diabetes Pedigree Function Value')
    with col2 :
        Age=st.text_input('Age Value')
        
        
    
    
    
    
    
    
    
    
     
    #code for prediction
    diab_diagnosis=''
    #creating a button for  predictuon
    if st.button('Diabetes Test Result'):
        diagnosis=diabetes_model.predict([[Pregnancies,Glucose,BloodPressure,SkinThickness,Insulin,BMI,DiabetesPedigreeFunction,Age]])
        
        if(diagnosis[0]==1):
            diab_diagnosis='the person is diabetic'
        else:
            diab_diagnosis="the person in not diabetic"
    st.success(diab_diagnosis)        
        
   
     
    
    
#heart disesae prediction
if selected==('Heart Disease Prediction'):
    #page title
    st.title("Heart Disease Prediction using Ml")  
    #getting data from user
    col1,col2,col3=st.columns(3)
    with col1:
        age=st.text_input('Age Value')
    with col2:
        sex=st.text_input('Gender')
    with col3:
        cp=st.text_input('Chest Pain Type')
    with col1:
        trestbps=st.text_input('Resting Blood Pressure')
    with col2:
        chol=st.text_input('serum cholestrol in mg/dl')
    with col3:
        fbs=st.text_input('fasting blood sugar')
    with col1:
        restecg=st.text_input('resting electrocardiographic results')
    with col2 :
        thalach=st.text_input('Heart rate during physical activity')
    with col3:
        exang=st.text_input('Exercise Induced Angina')
    with col1:
        oldpeak=st.text_input('ST depression induced by exercise')
    with col2:
        slope=st.text_input('Slope of peak exercise ST segment ')
    with col3:
        ca=st.text_input('major vessels coloured by flurosopy')
    with col1:
        thal=st.text_input('thal: 1=normal; 2=fixed defect; 3=reversible defect')
    
    
    #code for prediction
    heart_diagnosis=''
    #creating button for prediction
    if st.button('Heart Disease Test Result'):
        user_input=[age,sex,cp,trestbps,chol,fbs,restecg,thalach,exang,oldpeak,slope,ca,thal]
        user_input = [float(x) for x in user_input]

        heart_prediction = heart_disease_model.predict([user_input])
        
        if(heart_prediction[0]==1):
            heart_diagnosis='the person is having heart disease'
        else:
            heart_diagnosis='the person does not have any heart disease'
    st.success(heart_diagnosis)
     
    
    