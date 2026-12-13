# Tourism Experience Analytics

A Streamlit application for tourism data analysis, visitor-mode classification,
attraction-rating prediction, and attraction recommendations.

## Project files

- `app.py` — main Streamlit application.
- `requirements.txt` — Python libraries required by the application.
- `README.md` — project overview and setup instructions.

## Required data folder

Create a folder named `data` in the same directory as `app.py` and place these
Excel files inside it:

- `User.xlsx`
- `Transaction.xlsx`
- `Type.xlsx`
- `Mode.xlsx`
- `Region.xlsx`
- `Country.xlsx`
- `Continent.xlsx`
- `City.xlsx`
- `Item.xlsx`

The filenames must match exactly.

## Run the application locally

1. Install Python 3.10 or newer.
2. Open a terminal in the project directory.
3. Install the required libraries:

   ```bash
   pip install -r requirements.txt
   ```

4. Start the application:

   ```bash
   streamlit run app.py
   ```

5. Streamlit will open the application in your web browser.

## Application sections

1. **Dashboard** — transaction, user, attraction, rating, and visit-mode insights.
2. **Visit Mode Prediction** — estimates a likely visit mode using a Random Forest classifier.
3. **Rating Prediction** — estimates an attraction rating using a Random Forest regressor.
4. **Attraction Recommendations** — ranks attractions using historical average ratings and visit counts.
5. **Data Explorer** — previews datasets and allows CSV downloads.

## Important note

Predictions are estimates based on the supplied historical dataset. The
recommendation section is a popularity-and-rating-based baseline; it is not a
full collaborative-filtering recommendation model. Check column names and data
quality if your source Excel files differ from the expected project structure.
