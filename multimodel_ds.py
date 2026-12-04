# Multimodel
# A Model/LLM which can process all text, Images, Videos and Audios.
# e.g Gemini is a multimodel

# libraries
import streamlit as st
from dotenv import load_dotenv  # will help to load API key
from langchain_google_genai import ChatGoogleGenerativeAI

# Loading the API key
load_dotenv()

# intitalize the model 
model = ChatGoogleGenerativeAI(
    model = "gemini-3.5-flash-lite",
    temperature = 0.2  # lower temp means just tell as it is
)



# Building frontend of the application
st.title("Multimodel System")

st.subheader("Choose the input data format")
option = st.selectbox("Choose data type",
                      ["Text", "Image", "Audio", "Video"])

# Process the text data
if option == "Text":
    text = st.text_area("Enter your query")
    if st.button("Press"):
        response = model.invoke(text)
        st.write(response.content)

# process the image data
elif option == "Image":
    image = st.file_uploader("Upload Image", type = ["jpg", "jpeg", "png"])

    question = st.text_input("Ask me anything about uploaded image")

    if st.button("Press"):
        image_bytes = image.read() # reading image in byte format

        # compose message to pass to LLM
        # Message consist of Question  + Image data
        message = [
            {
                "type" : "text",
                "text" : question
            },
            {
                "type" : "image_url",
                "image_url" : (
                    f"data: {image.type};"  # telling llm about the type of image
                    f"base64,"   # datatype supported by LLM
                    f"{__import__('base64').b64encode(image_bytes).decode()}"  # convert image data to base64
                )
            }
        ]

        response = model.invoke([{"role" : "user", "content" : message}])
        st.write(response.content)

