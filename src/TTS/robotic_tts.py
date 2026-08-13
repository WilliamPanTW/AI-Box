# install dependence with 
# pip install pyttsx3
import pyttsx3 

engine = pyttsx3.init() 
response_text = "Hello, I am your assistant!" 
engine.save_to_file(response_text, "response.wav") 
engine.runAndWait()
