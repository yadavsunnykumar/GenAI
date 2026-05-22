# Questions

## 1. Data Dashboard (Classic)

1. **Choose and Load the Dataset**
   - Decide on a dataset (Iris dataset, stock prices, etc.)
   - Load the dataset into a Pandas DataFrame
   - Clean/inspect the dataset (e.g., check for missing values)

2. **Set Up Streamlit App Structure**
   - Create a Python script (e.g., `app.py`)
   - Add the Streamlit entry point

3. **Add a Sidebar for Dataset Filters**
   - Use Streamlit widgets to allow interactive exploration

4. **Add Visualizations**
   - Use Streamlit's chart elements to create visualizations like:
     - Scatter plots
     - Histograms / Box plots
     - Line charts

---

## 2. Classification App via LLM Prompt

1. **Dataset Preparation**
   - Choose a structured dataset
     - Example: UCI Wine Quality dataset (from scikit-learn)
   - Select the features (e.g., acidity, pH, alcohol) and target (quality score 1–10)

2. **Train a Traditional ML Model**
   - Use scikit-learn to build a regression or classification model
   - Save the trained model

3. **LLM Prompting Setup**
   - Input the values of selected features from the user
   - Convert features into a natural language prompt and pass this to LLM to predict the score
   - Parse the response to extract the score

4. **Streamlit App Development**
   - UI for feature input: Use `st.number_input`, `st.slider`, or `st.text_input` for each feature
   - Display results — show both predicted quality scores:
     - LLM prediction
     - ML model prediction

---

## 3. Chat Interface (GenAI)

1. **Chat UI Setup in Streamlit**
   - Create a basic chat interface

2. **LLM Backend Setup**
   - Choose and configure an LLM API

3. **Embedding & Indexing (RAG)**
   - Chunk document into smaller pieces
   - Generate embeddings
   - Store embeddings in a vector store (e.g., FAISS)

4. **Implement Vector Search**
   - On user question, embed the query
   - Search top-k similar chunks and return those chunks as context for prompting

5. **Display Response in Chat**
   - Display all messages with alternating chat bubbles
   - Optionally show retrieved context (add expandable section to reveal context used)
