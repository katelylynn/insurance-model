import pandas as pd


def predict_on_test(classifier, regressor, output_csv):
    # CLASSIFICATION
    trainbinary = pd.read_csv('../../../data/old/trainbinary_original.csv')
    trainbinary.drop(columns=['rowIndex'], inplace=True)

    trainbinary_data = trainbinary.drop(columns=['ClaimAmount'])
    trainbinary_labels = trainbinary['ClaimAmount']

    classifier.fit(trainbinary_data, trainbinary_labels)

    testset = pd.read_csv('../../../data/testset.csv')
    predictions = classifier.predict(testset.drop(columns=['rowIndex']))

    # DATA SPLIT
    nonzero_samples = testset[predictions.astype(bool)]
    zero_samples = testset[~predictions.astype(bool)]

    # REGRESSION
    trainnozeros = pd.read_csv('../../../data/trainnozeros.csv')
    trainnozeros.drop(columns=['rowIndex'], inplace=True)

    trainnozeros_data = trainnozeros.drop(columns=['ClaimAmount'])
    trainnozeros_labels = trainnozeros['ClaimAmount']

    regressor.fit(trainnozeros_data, trainnozeros_labels)
    predictions = regressor.predict(nonzero_samples.drop(columns=['rowIndex']))

    # DATA MERGE
    zero_samples = zero_samples.copy()
    zero_samples.loc[:, 'ClaimAmount'] = 0.0
    nonzero_samples = nonzero_samples.copy()
    nonzero_samples.loc[:, 'ClaimAmount'] = predictions

    combined_samples = pd.concat([zero_samples, nonzero_samples])
    combined_samples = combined_samples.sort_values(by='rowIndex')
    combined_samples = combined_samples.filter(
        items=['rowIndex', 'ClaimAmount'])
    combined_samples.to_csv(output_csv, index=False)
