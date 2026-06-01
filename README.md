# 🏠 House Price Prediction

A machine learning project that predicts California house prices using **Linear Regression** and **Random Forest Regressor**, with an interactive **Streamlit** web application for real-time predictions.

---

## 📌 Project Overview

This project uses the **California Housing Dataset** (built into scikit-learn) to build and compare two regression models. The goal is to predict the **median house value** of a residential block based on features like income, house age, number of rooms, and geographic location.

A clean Streamlit UI allows users to input house features through sliders and instantly see the predicted price.


## 📁 Project Structure

```
house-price-prediction/
│
├── app.py                          # Streamlit web application (UI + model)
├── house_price_prediction.ipynb    # Jupyter Notebook (EDA + model training)
├── requirements.txt                # Python dependencies
└── README.md                       # Project documentation
```

---

## 📊 Dataset

- **Source:** California Housing Dataset (`sklearn.datasets.fetch_california_housing`)
- **Samples:** 20,640 rows
- **Features:** 8 input features
- **Target:** `MedHouseVal` — Median house value (in $100,000 units)

| Feature | Description |
|---|---|
| `MedInc` | Median income of households in the block |
| `HouseAge` | Median age of houses in the block |
| `AveRooms` | Average number of rooms per house |
| `AveBedrms` | Average number of bedrooms per house |
| `Population` | Total population of the block |
| `AveOccup` | Average number of occupants per house |
| `Latitude` | Geographic latitude of the block |
| `Longitude` | Geographic longitude of the block |

---

## 🤖 Models Used

| Model | Description |
|---|---|
| **Linear Regression** | Baseline model; features scaled using `StandardScaler` |
| **Random Forest Regressor** | Ensemble model; 100 decision trees, `random_state=42` |

---

## 📈 Model Evaluation

Models are evaluated using three standard regression metrics:

| Metric | Description |
|---|---|
| **R² Score** | Proportion of variance explained by the model (closer to 1.0 is better) |
| **MAE** | Mean Absolute Error — average prediction error in dollars |
| **RMSE** | Root Mean Squared Error — penalises larger errors more than MAE |

> Random Forest significantly outperforms Linear Regression on this dataset due to non-linear relationships between features.

---

## 🚀 How to Run

### 1. Clone the Repository

```bash
git clone https://github.com/kartikrana07/house-price-prediction.git
cd house-price-prediction
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the Streamlit App

```bash
streamlit run app.py
```

The app will open automatically in your browser at `http://localhost:8501`

### 4. (Optional) Run the Jupyter Notebook

```bash
jupyter notebook house_price_prediction.ipynb
```

---

## 📦 Requirements

```
streamlit
scikit-learn
pandas
numpy
matplotlib
seaborn
```

Install all at once:

```bash
pip install streamlit scikit-learn pandas numpy matplotlib seaborn
```

---

## 🎯 Key Learnings

- Performed **Exploratory Data Analysis (EDA)** — distribution plots, correlation heatmap
- Applied **StandardScaler** for feature normalization before Linear Regression
- Used `@st.cache_resource` in Streamlit to train the model only once (performance optimization)
- Compared two regression models using MAE, RMSE, and R² metrics
- Visualized **feature importance** from Random Forest — `MedInc` (median income) is the strongest predictor of house price


---

## 👤 Author

**Kartik Rana**
- GitHub: [@kartikrana07](https://github.com/kartikrana07)
- LinkedIn: [linkedin.com/in/kartikrana-](https://linkedin.com/in/kartikrana-)
- Email: kartikrana8284@gmail.com

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).