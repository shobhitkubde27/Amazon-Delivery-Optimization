{
 "cells": [
  {
   "cell_type": "code",
   "execution_count": 21,
   "id": "00760f44-f083-4aa6-a674-083255ea5de7",
   "metadata": {},
   "outputs": [],
   "source": [
    "# Ensure no nulls in user input\n",
    "input_data = input_data.replace({np.nan: None})\n"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 12,
   "id": "e98d46c7-8bb2-4e67-ae57-c55c68be0cb9",
   "metadata": {},
   "outputs": [
    {
     "name": "stderr",
     "output_type": "stream",
     "text": [
      "2025-10-04 11:47:15.686 \n",
      "  \u001b[33m\u001b[1mWarning:\u001b[0m to view this Streamlit app on a browser, run it with the following\n",
      "  command:\n",
      "\n",
      "    streamlit run C:\\ProgramData\\anaconda3\\Lib\\site-packages\\ipykernel_launcher.py [ARGUMENTS]\n",
      "2025-10-04 11:47:15.689 Session state does not function when running a script without `streamlit run`\n"
     ]
    }
   ],
   "source": [
    "import streamlit as st\n",
    "import pandas as pd\n",
    "import numpy as np\n",
    "import joblib\n",
    "import matplotlib.pyplot as plt\n",
    "import seaborn as sns\n",
    "\n",
    "# Load trained model\n",
    "model = joblib.load(\"delivery_model.pkl\")\n",
    "\n",
    "st.title(\"📦 Amazon Delivery Time Prediction App\")\n",
    "\n",
    "# Sidebar inputs\n",
    "st.sidebar.header(\"Input Delivery Details\")\n",
    "\n",
    "agent_age = st.sidebar.slider(\"Agent Age\", 18, 60, 30)\n",
    "agent_rating = st.sidebar.slider(\"Agent Rating\", 1.0, 5.0, 4.5, 0.1)\n",
    "distance = st.sidebar.number_input(\"Distance (km)\", min_value=0.1, max_value=50.0, value=5.0)\n",
    "\n",
    "weather = st.sidebar.selectbox(\"Weather\", [\"Sunny\", \"Rainy\", \"Cloudy\"])\n",
    "traffic = st.sidebar.selectbox(\"Traffic\", [\"Low\", \"Medium\", \"High\"])\n",
    "vehicle = st.sidebar.selectbox(\"Vehicle\", [\"Bike\", \"Car\", \"Scooter\"])\n",
    "area = st.sidebar.selectbox(\"Area\", [\"Urban\", \"Semi-Urban\", \"Rural\"])\n",
    "category = st.sidebar.selectbox(\"Category\", [\"Electronics\", \"Clothing\", \"Grocery\"])\n",
    "\n",
    "# Create input DataFrame\n",
    "input_data = pd.DataFrame({\n",
    "    \"Agent_Age\": [agent_age],\n",
    "    \"Agent_Rating\": [agent_rating],\n",
    "    \"Distance_km\": [distance],\n",
    "    \"Weather\": [weather],\n",
    "    \"Traffic\": [traffic],\n",
    "    \"Vehicle\": [vehicle],\n",
    "    \"Area\": [area],\n",
    "    \"Category\": [category]\n",
    "})\n",
    "\n",
    "# Predict button\n",
    "if st.sidebar.button(\"Predict Delivery Time\"):\n",
    "    prediction = model.predict(input_data)[0]\n",
    "    st.success(f\"⏱️ Estimated Delivery Time: {round(prediction, 2)} minutes\")\n",
    "\n",
    "# Optional: EDA Section\n",
    "st.header(\"📊 Exploratory Data Analysis (EDA)\")\n",
    "uploaded_file = st.file_uploader(\"Upload dataset for visualization\", type=\"csv\")\n",
    "\n",
    "if uploaded_file:\n",
    "    amz = pd.read_csv(uploaded_file)\n",
    "    st.write(\"### Dataset Preview\", amz.head())\n",
    "\n",
    "    st.write(\"### Delivery Time Distribution\")\n",
    "    fig, ax = plt.subplots()\n",
    "    sns.histplot(amz['Delivery_Time'], bins=20, kde=True, ax=ax)\n",
    "    st.pyplot(fig)\n",
    "\n",
    "    st.write(\"### Distance vs Delivery Time\")\n",
    "    fig, ax = plt.subplots()\n",
    "    sns.scatterplot(x=amz['Distance_km'], y=amz['Delivery_Time'], hue=amz['Traffic'], ax=ax)\n",
    "    st.pyplot(fig)\n",
    "\n",
    "    st.write(\"### Correlation Heatmap\")\n",
    "    fig, ax = plt.subplots()\n",
    "    sns.heatmap(amz.corr(numeric_only=True), annot=True, cmap=\"coolwarm\", ax=ax)\n",
    "    st.pyplot(fig)\n"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 14,
   "id": "825e866b-89e1-4989-a441-fa3d718024ac",
   "metadata": {},
   "outputs": [
    {
     "data": {
      "text/plain": [
       "'C:\\\\Users\\\\SHOBHIT KUBDE\\\\amazon_delivery'"
      ]
     },
     "execution_count": 14,
     "metadata": {},
     "output_type": "execute_result"
    }
   ],
   "source": [
    "import os\n",
    "os.getcwd()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "d8660e23-c99f-4c13-be3b-57240b1eb64d",
   "metadata": {},
   "outputs": [],
   "source": []
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python [conda env:base] *",
   "language": "python",
   "name": "conda-base-py"
  },
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.12.7"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 5
}
