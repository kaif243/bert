from transformers import pipeline

def load_model():

    classifier = pipeline(
        "text-classification",
        model="textattack/bert-base-uncased-imdb"
    )

    return classifier