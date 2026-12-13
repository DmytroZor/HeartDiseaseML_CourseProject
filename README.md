# Heart Disease Classification

Comparison of logistic regression, support vector machines and random forests on the [UCI Cleveland dataset](data/README.md).

## Run

Python 3.12 or 3.13. Commands run from the project root.

~~~sh
python -m pip install -r requirements.txt
python run_app.py
~~~

Streamlit runs at http://localhost:8501 by default. The app uses the trained model in `models/` and requires all 13 features. Sample inputs are in `models/examples.json`.

## Training and tests

Training replaces model files in `models/` and writes results to `reports/`.

~~~sh
python research.py
python -m unittest discover -s tests -v
~~~

Google Colab — `research.ipynb` → Runtime → Run all → `colab_results.zip`.

## Warning

Educational prototype only. Unsuitable for self-diagnosis. Evaluation used a held-out UCI Cleveland subset. No external clinical validation was performed.

Навчальний прототип. Непридатний для самодіагностики. Модель оцінено на відкладеній підвибірці UCI Cleveland. Зовнішню клінічну валідацію не проведено.
