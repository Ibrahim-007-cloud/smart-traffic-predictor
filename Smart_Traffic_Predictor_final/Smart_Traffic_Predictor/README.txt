SMART TRAFFIC AND LATE ARRIVAL PREDICTOR  (MA-301 Probability & Statistics, Air University)

HOW TO RUN (Windows / Mac, Python 3.10+ installed)
1. Open this folder in VS Code (File > Open Folder).
2. Open a terminal (Terminal > New Terminal) and run:
     python -m pip install -r requirements.txt
     python -m streamlit run app.py
3. The dashboard opens in your browser at http://localhost:8501
   To stop it, press Ctrl + C in the terminal.

FILES
  data.csv          200 simulated trips (seed 42). Times are minutes since midnight (e.g. 480 = 08:00).
  generate_data.py  Recreates data.csv exactly: python generate_data.py
  analysis.py       Z-test, Welch T-test, Chi-square test
  predictor.py      Multiple linear regression (75% train / 25% test), MAE, late-risk estimate
  app.py            Streamlit dashboard (Home, Dataset, Statistical Analysis, Hypothesis Testing, Traffic Predictor)

DATA NOTE
The simulation assumes travel time = 5 + distance x transport rate + traffic delay + random noise (SD 8 min).
Rates: Car 1.6, Motorcycle 1.3, Bus/Van 2.0 min per km. Traffic delay: Light 0, Moderate 10, Heavy 25 min.
Findings describe the simulated data, not a real student survey.
