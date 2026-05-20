#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Apr  3 13:24:45 2025

@author: yashgupta
"""

from fastapi import FastAPI
from pydantic import BaseModel
import pickle
import json



app=FastAPI()

class model_input(BaseModel):
    Gender:float
    Age:float
    Height:float
    Weight:float
    Duration:float
    Heart_Rate:float
    Body_Temp:float

#loading th saved model
calorie_model=pickle.load(open('model_pkl.sav','rb'))

@app.post('/calories_prediction')     #when we wnat to give input to our model
def calorie (input_parameters: model_input):     #value send by the user (input_parameter)
    input_data= input_parameters.json()
    input_dictionary = json.loads(input_data) 
    
    gen=input_dictionary['Gender']
    ag=input_dictionary['Age']
    he=input_dictionary['Height']
    we=input_dictionary['Weight']
    dur=input_dictionary['Duration']
    hr=input_dictionary['Heart_Rate']
    bt=input_dictionary['Body_Temp']
    
    input_list=[[gen,ag,he,we,dur,hr,bt]]
    
    
    
      
    prediction = calorie_model.predict(input_list)
    
    
    return float(prediction[0])
    


    
     
