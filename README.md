# Fruit Classification and Ripeness Detection (CSDS4208)

CNN that predicts fruit type and ripeness (e.g. `apple_ripe`) from an image, with a Streamlit app.

## Dataset layout
Put one folder per class inside `dataset/` (folder name = class label):

    dataset/apple_unripe/*.jpg
    dataset/apple_ripe/*.jpg
    dataset/apple_overripe/*.jpg
    ... (same for banana, mango, orange)

Each class folder needs at least 10 images. The split (70% train / 15% validation / 15% test) is done inside `train.py`.

## Run
    pip install -r requirements.txt
    python train.py            # trains, evaluates, saves model + plots in artifacts/
    streamlit run app.py       # web app

## Files
- `train.py` : load data, build CNN, train, evaluate (accuracy, loss, confusion matrix), save model
- `app.py` : Streamlit app (upload an image, get fruit type, ripeness and confidence)
- `artifacts/` : created by `train.py` (model, class names, plots)
