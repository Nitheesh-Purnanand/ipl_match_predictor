# IPL Match Winner Predictor

An end-to-end Machine Learning web application that predicts the winner of an IPL (Indian Premier League) match based on historical ball-by-ball and match delivery data.

## 🚀 Features

- **ML-Powered Predictions:** Uses a Random Forest Classifier trained on 260,000+ historical ball-by-ball deliveries across 1000+ matches to predict outcomes.
- **34 Comprehensive Features:** The model extracts and calculates 34 distinct features for prediction, grouped naturally by:
  - **Batting Metrics:** Average strike rates, batting averages, boundaries per match.
  - **Bowling Metrics:** Economies, bowling averages, wickets per match.
  - **Match Context:** Head-to-head win rates, venue win rates, city stats, toss advantage, and batting order.
  - **Player Quality:** Identifying star performers, all-rounders, and Player of the Match awards.
- **Unrestricted Player Selection:** Select your playing 11 from the *entire historic pool* of over 700 players. Because players frequently swap teams during auctions, you are not restricted to past team rosters.
- **Beautiful Frontend:** A sleek, dynamic interface that walks you through a 5-step process (Teams -> Players -> Venue -> Toss -> Predict) to construct your match scenario. Details and statistics for each feature are broken down into descriptive tabs.
- **Detailed Result Breakdown:** Go beyond a general confidence percentage. Examine exactly why a team was favored with contextual data on squad strength and historical constraints.

## 🛠 Tech Stack

- **Backend:** Python, Flask, Scikit-learn, NumPy. The backend handles the loading of raw CSVs, robust feature engineering, model training on startup (Random Forest), and REST API interaction.
- **Frontend:** HTML, Vanilla CSS (with modern aesthetics: gradients, glassmorphism), Vanilla JavaScript for consuming API data. No external frameworks required.
- **Data Source:** Expected to have `matches.csv` (match-level metadata) and `deliveries.csv` (ball-by-ball action).

## ⚙️ How It Works

1. **Initialization:** On server start, `app.py` parses `deliveries.csv` and `matches.csv`. It computes historical metrics (strike rates, economies, etc.) per player and calculates team-to-team, venue, and city win stats.
2. **Training:** A Random Forest Classifier validates the generated 34-feature training set and trains the final prediction model. This takes roughly 30-40 seconds the first time the server starts.
3. **Prediction:** You input two teams, 11 players for each, the proposed venue, and the toss details. The Flask API calculates the combined average statistics for those 22 players to compose an exact match scenario vector. The vector runs through the RF model and returns the winner and probability.

## 📦 Setup & Installation

### Prerequisites
Make sure you have Python 3 installed. You will need the dependencies defined in the project.

### Installation

1. **Install dependencies:**
   ```bash
   pip install flask flask-cors scikit-learn numpy
   ```

2. **Add the historical data:**
   Ensure both `matches.csv` and `deliveries.csv` are placed in the root directory alongside `app.py`.

3. **Start the server:**
   ```bash
   python app.py
   ```
   *Note: Because the server parses over 260k rows of CSV data and trains a Random Forest model dynamically, startup will take ~30-60 seconds before showing "🚀 Server ready!".*

4. **Access the Application:**
   Open a web browser and navigate to:
   ```
   http://localhost:5000
   ```
   This will serve the `predictor.html` interface.

## 📂 Project Structure

```
.
├── app.py           # Flask server, data parser, feature engineering, and RF model
├── predictor.html   # Main predictor user interface (served via / endpoint)
├── index.html       # Legacy match history viewer component
├── matches.csv      # Match-level dataset (User Provided)
└── deliveries.csv   # Ball-by-ball dataset (User Provided)
```
